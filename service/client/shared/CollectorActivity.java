package br.ipqm.fallclient;

import android.app.Activity;
import android.content.*;
import android.content.pm.PackageManager;
import android.os.*;
import android.graphics.BitmapFactory;
import android.widget.*;
import android.view.View;
import java.util.*;

/** Thin UI. Capture and inference continue when the activity is closed. */
public abstract class CollectorActivity extends Activity {
    protected abstract boolean phone();
    private Collector collector;
    private Spinner role,source,mode,combined;
    private EditText server,polarId;
    private CheckBox left,right;
    private final CheckBox[] display=new CheckBox[4];
    private final String[] individual={"P","M","S","F"};
    private Button toggle;private TextView status;private LinearLayout settings,results;
    private SharedPreferences prefs;private final Handler handler=new Handler(Looper.getMainLooper());
    private String lastRender="",lastSettings="";private boolean bound=false,starting=false;
    @Override public void onCreate(Bundle state){
        super.onCreate(state);prefs=getSharedPreferences("ipqm_settings",MODE_PRIVATE);
        ScrollView scroll=new ScrollView(this);LinearLayout root=column();root.setPadding(12,12,12,12);scroll.addView(root);setContentView(scroll);
        TextView title=new TextView(this);title.setText("IPqM-Fall");title.setTextSize(22);root.addView(title);
        settings=column();root.addView(settings);
        if(phone()){
            source=spinner(settings,"Chest source",new String[]{"Smartphone","Polar H10","None"},"source",0);
            polarId=field(settings,"Polar ID (optional)",prefs.getString("polar_id",""));
            left=check(settings,"Left watch via phone",prefs.getBoolean("left",false));right=check(settings,"Right watch via phone",prefs.getBoolean("right",false));
        }else role=spinner(settings,"Wrist",new String[]{"Left","Right"},"role",0);
        mode=spinner(settings,"Mode",phone()?new String[]{"Local recognition","Server"}:new String[]{"Local recognition","Server","Phone"},"mode",0);
        server=field(settings,"Server URL",prefs.getString("server","http://192.168.1.10:5000"));
        mode.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener(){public void onNothingSelected(android.widget.AdapterView<?> p){}public void onItemSelected(android.widget.AdapterView<?> p,View v,int pos,long id){server.setVisibility(pos==1?View.VISIBLE:View.GONE);}});
        toggle=new Button(this);toggle.setText("START");root.addView(toggle);toggle.setOnClickListener(v->{if(collector!=null&&collector.running){startService(new Intent(this,Collector.class).setAction("stop"));}else if(!starting)startCapture();});
        status=new TextView(this);root.addView(status);
        combined=spinner(root,"Combined display",new String[]{"PLMF","PLMFS","None"},"combined",0);
        for(int i=0;i<4;i++)display[i]=check(root,individual[i],prefs.getBoolean(individual[i],true));
        results=column();root.addView(results);
    }
    private LinearLayout column(){LinearLayout l=new LinearLayout(this);l.setOrientation(LinearLayout.VERTICAL);return l;}
    private Spinner spinner(LinearLayout root,String label,String[] options,String key,int def){TextView t=new TextView(this);t.setText(label);root.addView(t);Spinner s=new Spinner(this);ArrayAdapter<String> a=new ArrayAdapter<>(this,android.R.layout.simple_spinner_item,options);a.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);s.setAdapter(a);s.setSelection(Math.min(options.length-1,Math.max(0,prefs.getInt(key,def))));root.addView(s);return s;}
    private EditText field(LinearLayout root,String label,String value){EditText e=new EditText(this);e.setSingleLine();e.setHint(label);e.setText(value);root.addView(e);return e;}
    private CheckBox check(LinearLayout root,String label,boolean selected){CheckBox c=new CheckBox(this);c.setText(label);c.setChecked(selected);root.addView(c);return c;}
    private void startCapture(){
        int m=mode.getSelectedItemPosition();String src=phone()?new String[]{"imu","polar","none"}[source.getSelectedItemPosition()]:"imu";
        if(src.equals("polar")){
            String[] permissions=Build.VERSION.SDK_INT>=31?new String[]{android.Manifest.permission.BLUETOOTH_SCAN,android.Manifest.permission.BLUETOOTH_CONNECT}:new String[]{android.Manifest.permission.ACCESS_FINE_LOCATION};
            ArrayList<String> missing=new ArrayList<>();for(String p:permissions)if(checkSelfPermission(p)!=PackageManager.PERMISSION_GRANTED)missing.add(p);
            if(!missing.isEmpty()){requestPermissions(missing.toArray(new String[0]),71);return;}
        }
        String url=server.getText().toString().trim().replaceAll("/+$","");
        Intent i=new Intent(this,Collector.class).putExtra("phone",phone()).putExtra("device",phone()?"chest":role.getSelectedItemPosition()==0?"left":"right").putExtra("source",src).putExtra("mode",new String[]{"local","server","phone"}[m]).putExtra("base",url).putExtra("polar_id",phone()?polarId.getText().toString():"").putExtra("left",phone()&&left.isChecked()).putExtra("right",phone()&&right.isChecked());
        prefs.edit().putInt("mode",m).putString("server",url).putInt("role",phone()?0:role.getSelectedItemPosition()).putInt("source",phone()?source.getSelectedItemPosition():0).putString("polar_id",phone()?polarId.getText().toString():"").putBoolean("left",phone()&&left.isChecked()).putBoolean("right",phone()&&right.isChecked()).apply();
        starting=true;toggle.setEnabled(false);startForegroundService(i);handler.postDelayed(()->{starting=false;toggle.setEnabled(true);},700);
    }
    @Override public void onRequestPermissionsResult(int code,String[] p,int[] r){super.onRequestPermissionsResult(code,p,r);if(code==71&&r.length>0){for(int v:r)if(v!=PackageManager.PERMISSION_GRANTED){status.setText("Bluetooth permission denied");return;}startCapture();}}
    private final ServiceConnection connection=new ServiceConnection(){public void onServiceConnected(ComponentName n,IBinder b){collector=((Collector.LocalBinder)b).get();}public void onServiceDisconnected(ComponentName n){collector=null;}};
    @Override protected void onStart(){super.onStart();bound=bindService(new Intent(this,Collector.class),connection,BIND_AUTO_CREATE);handler.post(refresh);}
    @Override protected void onStop(){handler.removeCallbacks(refresh);if(bound){unbindService(connection);bound=false;}collector=null;super.onStop();}
    private final Runnable refresh=new Runnable(){public void run(){render();handler.postDelayed(this,250);}};
    private void render(){
        boolean running=collector!=null&&collector.running;toggle.setText(running?"STOP":"START");
        for(int i=0;i<settings.getChildCount();i++)settings.getChildAt(i).setEnabled(!running&&!starting);
        status.setText(collector==null?"Stopped":collector.status);
        int c=combined.getSelectedItemPosition();SharedPreferences.Editor edit=prefs.edit().putInt("combined",c);List<String> selected=new ArrayList<>();if(c!=2)selected.add(c==0?"PLMF":"PLMFS");for(int i=0;i<4;i++){edit.putBoolean(individual[i],display[i].isChecked());if(display[i].isChecked())selected.add(individual[i]);}String displayKey=selected.toString();if(!displayKey.equals(lastSettings)){lastSettings=displayKey;edit.apply();}
        boolean local=running&&collector.mode.equals("local");Map<String,String> map=local&&System.currentTimeMillis()-collector.resultEnd<3500?collector.result:Collections.emptyMap();
        String signature=local+selected.toString()+map.toString();if(signature.equals(lastRender))return;lastRender=signature;results.removeAllViews();if(!local)return;
        for(String name:selected){String value=map.get(name);TextView t=new TextView(this);t.setText(name+": "+(value==null?"—":value));t.setTextSize(18);results.addView(t);String icon=icon(name,value);if(icon!=null)try(java.io.InputStream in=getAssets().open(icon+".png")){ImageView image=new ImageView(this);image.setImageBitmap(BitmapFactory.decodeStream(in));image.setBackgroundColor(android.graphics.Color.WHITE);image.setAdjustViewBounds(true);image.setMaxHeight(96);results.addView(image,new LinearLayout.LayoutParams(96,96));}catch(Exception ignored){}}
    }
    private String icon(String name,String label){if(label==null||label.equals("event"))return null;String base="PLMFS/";if(label.equals("fall")||label.equals("transition"))return base+label;if(name.equals("PLMFS"))return base+label;if(name.equals("PLMF")){if(label.equals("walking")||label.equals("down-stationary")||label.equals("upright-stationary"))return base+label+"-non-shooting";return base+label;}if(name.equals("P"))return base+(label.equals("upright")?"upright-stationary-non-shooting":"down-stationary-non-shooting");if(name.equals("M"))return base+(label.equals("moving")?"walking-non-shooting":"upright-stationary-non-shooting");if(name.equals("S")&&label.equals("shooting"))return "S/shooting";return base+"upright-stationary-non-shooting";}
}
