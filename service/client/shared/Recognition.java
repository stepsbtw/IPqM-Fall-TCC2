package br.ipqm.fallclient;

import java.io.*;
import java.util.*;

/** Android-independent recognition math; same feature order and RF as Python. */
final class Recognition {
    private final String[] labels;
    private final double[] mean, scale;
    private final Tree[] trees;
    private static final class Tree {
        int[] feature, left, right;
        double[] threshold, probabilities;
        int[] leafStart; byte[] classIndex;
        Tree(DataInputStream in, int classes) throws IOException {
            int n=in.readInt(), leaves=in.readInt(), nonzero=in.readInt();
            if(n<=0 || leaves<=0 || leaves>n) throw new IOException("Invalid RF tree");
            feature=new int[n]; left=new int[n]; right=new int[n]; threshold=new double[n];
            if(nonzero<leaves||nonzero>(long)leaves*classes)throw new IOException("Invalid probabilities");
            probabilities=new double[nonzero];classIndex=new byte[nonzero];leafStart=new int[leaves+1];
            int leaf=0, position=0;
            for(int i=0;i<n;i++) {
                feature[i]=in.readInt();
                if(feature[i]<0) {
                    feature[i]=-1-leaf;
                    int count=in.readInt();if(count<1||count>classes||position+count>nonzero)throw new IOException("Invalid sparse leaf");
                    leafStart[leaf++]=position;
                    for(int c=0;c<count;c++){int index=in.readUnsignedByte();if(index>=classes)throw new IOException("Invalid class");classIndex[position]=(byte)index;probabilities[position++]=in.readDouble();}
                } else { left[i]=in.readInt(); right[i]=in.readInt(); threshold[i]=in.readDouble(); }
            }
            leafStart[leaves]=position; if(leaf!=leaves||position!=nonzero) throw new IOException("Invalid leaf count");
        }
    }
    Recognition(InputStream input) throws IOException {
        try(DataInputStream in=new DataInputStream(new BufferedInputStream(input))) {
            if(in.readInt()!=0x49505132) throw new IOException("Invalid IPQ2 model");
            int n=in.readInt(), c=in.readInt();
            if(n<28||n>168||n%28!=0||c!=28) throw new IOException("Invalid feature or class count");
            labels=new String[c]; mean=new double[n]; scale=new double[n];
            for(int i=0;i<c;i++) labels[i]=in.readUTF();
            for(int i=0;i<n;i++) mean[i]=in.readDouble();
            for(int i=0;i<n;i++) scale[i]=in.readDouble();
            int count=in.readInt(); if(count<1||count>10000) throw new IOException("Invalid tree count");
            trees=new Tree[count]; for(int i=0;i<count;i++) trees[i]=new Tree(in,c);
        }
    }
    int featuresCount(){return mean.length;}
    double[] probabilities(float[] features) {
        if(features.length!=mean.length) throw new IllegalArgumentException("Feature count mismatch");
        float[] x=features.clone();
        for(int i=0;i<x.length;i++){ x[i]=(float)(x[i]-mean[i]); x[i]=(float)(x[i]/scale[i]); }
        double[] p=new double[labels.length];
        for(Tree t:trees) {
            int node=0;
            while(t.feature[node]>=0) node=x[t.feature[node]]<=t.threshold[node]?t.left[node]:t.right[node];
            int leaf=-1-t.feature[node];
            for(int j=t.leafStart[leaf];j<t.leafStart[leaf+1];j++)p[t.classIndex[j]&255]+=t.probabilities[j];
        }
        for(int c=0;c<p.length;c++) p[c]/=trees.length;
        return p;
    }
    String predict(float[] features){double[] p=probabilities(features);int best=0;for(int i=1;i<p.length;i++)if(p[i]>p[best])best=i;return labels[best];}
    // Samples: timestamp in ms, x/y/z. Output: 100 rows, exactly 50 Hz.
    static float[][] interpolate(double[][] rows,long end) {
        if(rows.length<2||rows.length>1000||rows[0][0]>end-2000||rows[rows.length-1][0]<end-20)throw new IllegalArgumentException("Incomplete coverage");
        for(int i=0;i<rows.length;i++){if(rows[i].length!=4)throw new IllegalArgumentException("Invalid row");for(double x:rows[i])if(!Double.isFinite(x))throw new IllegalArgumentException("Nonfinite sample");if(i>0&&rows[i][0]<=rows[i-1][0])throw new IllegalArgumentException("Timestamp order");}
        float[][] out=new float[100][3]; int r=1;
        for(int i=0;i<100;i++){
            long t=end-2000+i*20;
            while(r<rows.length-1&&rows[r][0]<t)r++;
            double[] a=rows[r-1],b=rows[r];
            if(t!=a[0]&&t!=b[0]&&b[0]-a[0]>150)throw new IllegalArgumentException("Interpolation gap >150ms");
            for(int j=0;j<3;j++)out[i][j]=(float)(t==a[0]?a[j+1]:t==b[0]?b[j+1]:a[j+1]+(b[j+1]-a[j+1])/(b[0]-a[0])*(t-a[0]));
        }
        return out;
    }
    // Modalities are in canonical chest/left/right, ACC/GYRO order.
    static float[] features(List<float[][]> sensors){
        int n=sensors.size()*4; double[][] channels=new double[n][100]; int k=0;
        for(float[][] sensor:sensors){
            for(int i=0;i<100;i++){
                float a=sensor[i][0],b=sensor[i][1],c=sensor[i][2];
                channels[3*k][i]=a;channels[3*k+1][i]=b;channels[3*k+2][i]=c;
                channels[sensors.size()*3+k][i]=(float)Math.sqrt(a*a+b*b+c*c);
            } k++;
        }
        float[] out=new float[n*7];
        for(int j=0;j<n;j++){
            double[] v=channels[j],sorted=v.clone();Arrays.sort(sorted);
            double avg=0, var=0, minad=Double.POSITIVE_INFINITY,maxad=0;
            for(double a:v)avg+=a;avg/=100;
            for(int i=0;i<100;i++){double d=v[i]-avg;var+=d*d;if(i>0){double ad=Math.abs(v[i]-v[i-1]);minad=Math.min(minad,ad);maxad=Math.max(maxad,ad);}}
            double[] stat={avg,Math.sqrt(var/100),sorted[0],sorted[99],(sorted[74]+.25*(sorted[75]-sorted[74]))-(sorted[24]+.75*(sorted[25]-sorted[24])),maxad,minad};
            for(int s=0;s<7;s++)out[s*n+j]=(float)stat[s];
        }return out;
    }
    static Map<String,String> mappings(String label){
        boolean fall=label.startsWith("fall-");
        boolean transition=Arrays.asList("kneel-down","prone-down","sit-down","stand-up").contains(label);
        boolean event=fall||transition;
        boolean shooting=label.endsWith("-shooting");
        boolean down=Arrays.asList("lying-left-side","lying-right-side","prone","supine","prone-shooting","crawling").contains(label);
        boolean moving=label.startsWith("walking")||label.startsWith("running")||label.equals("jumping")||label.equals("crawling");
        String pm=fall?"fall":transition?"transition":label.startsWith("running")?"running":label.equals("jumping")?"jumping":label.equals("crawling")?"down-moving":label.startsWith("walking")?"walking":down?"down-stationary":"upright-stationary";
        Map<String,String> out=new LinkedHashMap<>();
        out.put("PLMF",pm);out.put("PLMFS",Arrays.asList("walking","down-stationary","upright-stationary").contains(pm)?pm+(shooting?"-shooting":"-non-shooting"):pm);
        out.put("P",event?"event":down?"down":"upright");out.put("M",event?"event":moving?"moving":"stationary");out.put("S",event?"event":shooting?"shooting":"non-shooting");out.put("F",fall?"fall":"non-fall");return out;
    }
}
