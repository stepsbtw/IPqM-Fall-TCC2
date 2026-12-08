package br.ipqm.fallclient;

import android.app.*;
import android.content.*;
import android.hardware.*;
import android.os.*;
import android.util.Log;
import com.google.android.gms.wearable.*;
import org.json.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;

/** One foreground service for both applications. All buffer state lives on the main looper. */
public final class Collector extends Service implements SensorEventListener, MessageClient.OnMessageReceivedListener {
    static final int HZ=50;
    static final String[] DEVICES={"chest","left","right"};
    private final Handler main=new Handler(Looper.getMainLooper());
    private final ExecutorService workers=Executors.newFixedThreadPool(3);
    private final IBinder binder=new LocalBinder();
    final class LocalBinder extends Binder { Collector get(){return Collector.this;} }
    @Override public IBinder onBind(Intent i){return binder;}
    boolean running=false;
    String status="Stopped",mode="",device="",source="",base="";
    Map<String,String> result=Collections.emptyMap();
    long resultEnd=0, predictionCount=0;
    private final LinkedHashMap<String,List<String>> layout=new LinkedHashMap<>();
    private final TreeMap<Long,Map<String,JSONObject>> pending=new TreeMap<>();
    private final Map<String,String> sessions=new HashMap<>();
    private final Set<String> sending=new HashSet<>();
    private final ArrayList<double[]> acc=new ArrayList<>(),gyro=new ArrayList<>();
    private SensorManager sensors; private PolarH10 polar; private PowerManager.WakeLock wake;
    private boolean phone, listening, predicting;
    private String session=""; private double offset; private long lastSent,closed,anchor;
    private Recognition engine;

    static String modelPath(Map<String,List<String>> layout){
        return "models/"+String.join("-",layout.keySet())+(layout.containsKey("chest")?"/"+String.join("-",layout.get("chest")):"")+"/flat.rf";
    }
    @Override public int onStartCommand(Intent intent,int flags,int id){
        if(intent==null||"stop".equals(intent.getAction())){stopCapture();return START_NOT_STICKY;}
        if(running)return START_NOT_STICKY;
        NotificationManager nm=getSystemService(NotificationManager.class);
        nm.createNotificationChannel(new NotificationChannel("capture","IPqM-Fall capture",NotificationManager.IMPORTANCE_LOW));
        Intent launch=getPackageManager().getLaunchIntentForPackage(getPackageName());
        PendingIntent open=PendingIntent.getActivity(this,0,launch,PendingIntent.FLAG_IMMUTABLE|PendingIntent.FLAG_UPDATE_CURRENT);
        PendingIntent stop=PendingIntent.getService(this,1,new Intent(this,Collector.class).setAction("stop"),PendingIntent.FLAG_IMMUTABLE|PendingIntent.FLAG_UPDATE_CURRENT);
        startForeground(1,new Notification.Builder(this,"capture").setSmallIcon(android.R.drawable.ic_menu_compass).setContentTitle("IPqM-Fall").setContentText("Collecting movement data").setContentIntent(open).addAction(new Notification.Action.Builder(null,"Stop",stop).build()).setOngoing(true).build());
        try{startCapture(intent);}catch(Exception e){fail(e.getMessage());}
        return START_NOT_STICKY;
    }
    private void startCapture(Intent i)throws Exception{
        phone=i.getBooleanExtra("phone",false);device=i.getStringExtra("device");source=i.getStringExtra("source");mode=i.getStringExtra("mode");base=i.getStringExtra("base");
        layout.clear();
        if(phone){
            if(!source.equals("none"))layout.put("chest",source.equals("polar")?Arrays.asList("acc"):Arrays.asList("acc","gyro"));
            if(i.getBooleanExtra("left",false))layout.put("left",Arrays.asList("acc","gyro"));
            if(i.getBooleanExtra("right",false))layout.put("right",Arrays.asList("acc","gyro"));
        }else layout.put(device,Arrays.asList("acc","gyro"));
        if(layout.isEmpty())throw new IllegalArgumentException("Select at least one sensor device");
        if(mode.equals("server")){java.net.URL u=new java.net.URL(base);if(!Arrays.asList("http","https").contains(u.getProtocol())||u.getHost().isEmpty())throw new IllegalArgumentException("Invalid server URL");}
        acc.clear();gyro.clear();pending.clear();sessions.clear();sending.clear();result=Collections.emptyMap();resultEnd=0;predictionCount=0;anchor=0;lastSent=0;closed=0;predicting=false;engine=null;
        session=UUID.randomUUID().toString();String token=session;
        offset=System.currentTimeMillis()-SystemClock.elapsedRealtimeNanos()/1e6;
        running=true;status="Starting";
        wake=getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK,"ipqm:collector");wake.acquire();
        if(mode.equals("local")){
            String path=modelPath(layout);status="Loading model";
            workers.execute(()->{try{Recognition rf=new Recognition(getAssets().open(path));main.post(()->{if(active(token)){engine=rf;status="Waiting for complete window";}});}catch(Exception e){main.post(()->{if(active(token))fail("Cannot load "+path+": "+e.getMessage());});}});
        }
        if(phone&&(layout.containsKey("left")||layout.containsKey("right"))){
            listening=true;Wearable.getMessageClient(this).addListener(this).addOnFailureListener(e->{if(active(token))fail("Watch receiver: "+e.getMessage());});
        }
        if(!source.equals("none")){
            if(source.equals("polar")){
                polar=new PolarH10(this,HZ,i.getStringExtra("polar_id"),new PolarH10.Listener(){
                    public void message(String m){if(active(token))status=m;}
                    public void sample(long t,float[] xyz){if(active(token))add(acc,t,xyz);}
                    public void error(String m){if(active(token))fail(m);}
                });polar.start();
            } else {
                sensors=getSystemService(SensorManager.class);
                Sensor a=sensors.getDefaultSensor(Sensor.TYPE_ACCELEROMETER),g=sensors.getDefaultSensor(Sensor.TYPE_GYROSCOPE);
                if(a==null||g==null||!sensors.registerListener(this,a,20000)||!sensors.registerListener(this,g,20000))throw new IllegalStateException("Required IMU unavailable");
            }
        }
        if(!mode.equals("local")&&!source.equals("polar"))status="Collecting / waiting for windows";
    }
    private boolean active(String token){return running&&session.equals(token);}
    private void fail(String error){stopCapture();status=error==null?"Capture error":error;Log.e("IPqM",status);}
    private void stopCapture(){
        running=false;session="";if(sensors!=null)sensors.unregisterListener(this);sensors=null;
        if(polar!=null){polar.close();polar=null;}if(listening){Wearable.getMessageClient(this).removeListener(this);listening=false;}
        if(wake!=null&&wake.isHeld())wake.release();wake=null;
        pending.clear();acc.clear();gyro.clear();result=Collections.emptyMap();resultEnd=0;engine=null;
        status="Stopped";stopForeground(STOP_FOREGROUND_REMOVE);stopSelf();
    }
    @Override public void onDestroy(){stopCapture();workers.shutdownNow();super.onDestroy();}
    @Override public void onSensorChanged(SensorEvent e){if(!running||!source.equals("imu"))return;add(e.sensor.getType()==Sensor.TYPE_ACCELEROMETER?acc:gyro,e.timestamp,e.values);}
    @Override public void onAccuracyChanged(Sensor s,int a){}
    private void add(ArrayList<double[]> buffer,long time,float[] xyz){
        double t=offset+time/1e6;
        if(!buffer.isEmpty()&&buffer.get(buffer.size()-1)[0]>=t)return;
        buffer.add(new double[]{t,xyz[0],xyz[1],xyz[2]});
        while(buffer.size()>1&&(buffer.get(1)[0]<t-2500||buffer.size()>1000))buffer.remove(0);
        sendWindow();
    }
    private JSONArray window(ArrayList<double[]> b,long end)throws JSONException{
        if(b.size()<2||b.get(0)[0]>end-2000||b.get(b.size()-1)[0]<end-20)return null;
        int j=0;while(j+1<b.size()&&b.get(j+1)[0]<=end-2000)j++;
        JSONArray out=new JSONArray();for(;j<b.size();j++){double[] row=b.get(j);JSONArray a=new JSONArray();for(double x:row)a.put(x);out.put(a);if(row[0]>=end-20)break;}return out;
    }
    private void sendWindow(){
        boolean polarMode=source.equals("polar");if(acc.isEmpty()||(!polarMode&&gyro.isEmpty()))return;
        double latest=acc.get(acc.size()-1)[0];if(!polarMode)latest=Math.min(latest,gyro.get(gyro.size()-1)[0]);
        long end=(long)Math.floor((latest+20)/1000)*1000;if(end<=lastSent)return;
        try{
            JSONArray a=window(acc,end),g=polarMode?null:window(gyro,end);if(a==null||(!polarMode&&g==null))return;
            JSONObject streams=new JSONObject().put("acc",a);if(g!=null)streams.put("gyro",g);
            JSONObject packet=new JSONObject().put("device",device).put("session",session).put("window_end_ms",end).put("streams",streams);
            if(polarMode)packet.put("source","polar_h10");lastSent=end;route(packet);
        }catch(Exception e){status=e.toString();}
    }
    @Override public void onMessageReceived(MessageEvent event){
        if(!Transport.PATH.equals(event.getPath()))return;
        byte[] raw=event.getData();main.post(()->{if(!running||!phone)return;try{JSONObject p=new JSONObject(new String(raw,StandardCharsets.UTF_8));String d=p.getString("device");if(!d.equals("chest")&&layout.containsKey(d))route(p);}catch(Exception e){status="Invalid watch window";}});
    }
    private void route(JSONObject packet)throws JSONException{
        String d=packet.getString("device");long end=packet.getLong("window_end_ms");long age=System.currentTimeMillis()-end;
        if(age>3000||age<-1000||end%1000!=0||!layout.containsKey(d))return;
        if(mode.equals("local")){receive(packet);return;}
        if(!sending.add(d))return; // A slow link drops windows, never queues historical data.
        String token=session,destination=mode,url=base;byte[] data=packet.toString().getBytes(StandardCharsets.UTF_8);
        workers.execute(()->{String message;try{if(destination.equals("phone"))Transport.phone(this,data);else Transport.http(url,data);message="Sent "+d+" window";}catch(Exception e){message="Send "+d+": "+e.getMessage();}String m=message;main.post(()->{if(active(token)){sending.remove(d);status=m;}});});
    }
    private void receive(JSONObject p)throws JSONException{
        if(engine==null)return;
        String d=p.getString("device"),s=p.getString("session");long end=p.getLong("window_end_ms");if(end<=closed)return;
        if(anchor==0)anchor=end;
        String prev=sessions.put(d,s);if(prev!=null&&!prev.equals(s)){for(Map<String,JSONObject> slot:pending.values())slot.remove(d);result=Collections.emptyMap();resultEnd=0;}
        pending.computeIfAbsent(end,k->new HashMap<>()).putIfAbsent(d,p);
        while(pending.size()>3)pending.pollFirstEntry();
        pending.headMap(System.currentTimeMillis()-3000,false).clear();
        ready();
    }
    private void ready(){
        if(predicting||engine==null||pending.isEmpty())return;
        long end=0;Map<String,JSONObject> slot=null;
        for(var e:pending.descendingMap().entrySet())if(e.getValue().keySet().containsAll(layout.keySet())){end=e.getKey();slot=e.getValue();break;}
        if(slot==null){status="Waiting for matching windows";return;}
        pending.headMap(end,true).clear();closed=end;if(System.currentTimeMillis()-end>3000)return;
        predicting=true;long windowEnd=end,windowId=1+(end-anchor)/1000;String token=session;Recognition model=engine;
        Map<String,JSONObject> packets=slot;Map<String,List<String>> config=new LinkedHashMap<>(layout);
        workers.execute(()->{
            Map<String,String> output=null;String message;long t=SystemClock.elapsedRealtimeNanos();
            try{
                List<float[][]> all=new ArrayList<>();for(var e:config.entrySet())for(String sensor:e.getValue()){
                    JSONArray rows=packets.get(e.getKey()).getJSONObject("streams").getJSONArray(sensor);double[][] raw=new double[rows.length()][4];
                    for(int j=0;j<rows.length();j++){JSONArray row=rows.getJSONArray(j);if(row.length()!=4)throw new JSONException("Invalid sample");for(int k=0;k<4;k++)raw[j][k]=row.getDouble(k);}
                    all.add(Recognition.interpolate(raw,windowEnd));
                }
                output=Recognition.mappings(model.predict(Recognition.features(all)));message="Window #"+windowId+" · "+((SystemClock.elapsedRealtimeNanos()-t)/1e6)+" ms";
            }catch(Exception e){message="Skipped #"+windowId+": "+e.getMessage();}
            Map<String,String> values=output;String m=message;
            main.post(()->{if(active(token)){predicting=false;status=m;if(values!=null){result=values;resultEnd=windowEnd;predictionCount++;Log.i("IPqM",m+" "+values);}ready();}});
        });
    }
}
