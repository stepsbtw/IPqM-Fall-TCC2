package br.ipqm.fallclient;

import android.annotation.SuppressLint;
import android.bluetooth.*;
import android.bluetooth.le.*;
import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.UUID;

/** H10 raw PMD ACC over Android BLE; callbacks delivered on main thread. */
@SuppressLint("MissingPermission")
final class PolarH10 {
    interface Listener { void message(String message); void sample(long elapsedNs, float[] xyz); void error(String message); }
    private static final UUID SERVICE=UUID.fromString("fb005c80-02e7-f387-1cad-8acd2d8df0c8");
    private static final UUID CONTROL=UUID.fromString("fb005c81-02e7-f387-1cad-8acd2d8df0c8");
    private static final UUID DATA=UUID.fromString("fb005c82-02e7-f387-1cad-8acd2d8df0c8");
    private static final UUID CCCD=UUID.fromString("00002902-0000-1000-8000-00805f9b34fb");
    private final Context context; private final Listener listener; private final int hz; private final String id;
    private final Handler main=new Handler(Looper.getMainLooper());
    private BluetoothLeScanner scanner; private BluetoothGatt gatt; private BluetoothGattCharacteristic control,data;
    private boolean active, scanning, streaming; private long offset=Long.MAX_VALUE, previous=0;
    PolarH10(Context context,int hz,String id,Listener listener){this.context=context;this.hz=hz;this.id=id.trim();this.listener=listener;}
    private final Runnable timeout=()->{if(active&&!streaming)fail("Polar connection/stream timeout");};
    void start(){
        active=true;
        try {
            BluetoothManager manager=(BluetoothManager)context.getSystemService(Context.BLUETOOTH_SERVICE);
            BluetoothAdapter adapter=manager.getAdapter();
            if(adapter==null||!adapter.isEnabled()){fail("Enable Bluetooth first");return;}
            scanner=adapter.getBluetoothLeScanner(); if(scanner==null){fail("BLE scanner unavailable");return;}
            scanning=true; listener.message("Searching for Polar H10…");
            scanner.startScan(null,new ScanSettings.Builder().setScanMode(ScanSettings.SCAN_MODE_LOW_LATENCY).build(),scan);
            main.postDelayed(timeout,25000);
        }catch(Exception e){fail(e.toString());}
    }
    private final ScanCallback scan=new ScanCallback(){
        @Override public void onScanResult(int type,ScanResult result){main.post(()->{
            if(!active||!scanning)return;
            String name=result.getScanRecord()==null?null:result.getScanRecord().getDeviceName();
            if(name==null)name=result.getDevice().getName();
            if(name==null||!name.startsWith("Polar H10")||(!id.isEmpty()&&!name.endsWith(id)&&!result.getDevice().getAddress().equalsIgnoreCase(id)))return;
            stopScan(); listener.message("Connecting to "+name);
            try{gatt=result.getDevice().connectGatt(context,false,callback,BluetoothDevice.TRANSPORT_LE);}catch(Exception e){fail(e.toString());}
        });}
        @Override public void onScanFailed(int code){main.post(()->fail("BLE scan failed: "+code));}
    };
    private void stopScan(){if(scanning){scanning=false;try{scanner.stopScan(scan);}catch(Exception ignored){}}}
    private void fail(String reason){if(!active)return;close();listener.error(reason);}
    void close(){active=false;streaming=false;main.removeCallbacks(timeout);stopScan();if(gatt!=null){try{gatt.disconnect();gatt.close();}catch(Exception ignored){}gatt=null;}}
    private boolean valid(BluetoothGatt g){return active&&g==gatt;}
    private void enable(BluetoothGattCharacteristic c){
        BluetoothGattDescriptor d=c.getDescriptor(CCCD);
        if(d==null||!gatt.setCharacteristicNotification(c,true)){fail("PMD notification unavailable");return;}
        d.setValue((c.getProperties()&BluetoothGattCharacteristic.PROPERTY_NOTIFY)!=0?BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE:BluetoothGattDescriptor.ENABLE_INDICATION_VALUE);
        if(!gatt.writeDescriptor(d))fail("Cannot enable PMD notification");
    }
    private final BluetoothGattCallback callback=new BluetoothGattCallback(){
        @Override public void onConnectionStateChange(BluetoothGatt g,int status,int state){main.post(()->{
            if(!valid(g))return;
            if(status!=BluetoothGatt.GATT_SUCCESS||state==BluetoothProfile.STATE_DISCONNECTED){fail("Polar disconnected: "+status);return;}
            if(state==BluetoothProfile.STATE_CONNECTED&&!g.requestMtu(232)&&!g.discoverServices())fail("Cannot discover Polar services");
        });}
        @Override public void onMtuChanged(BluetoothGatt g,int mtu,int status){main.post(()->{if(valid(g)&&!g.discoverServices())fail("Cannot discover Polar services");});}
        @Override public void onServicesDiscovered(BluetoothGatt g,int status){main.post(()->{
            if(!valid(g))return; BluetoothGattService s=g.getService(SERVICE);
            if(status!=0||s==null){fail("Polar PMD service missing; update H10 firmware");return;}
            control=s.getCharacteristic(CONTROL);data=s.getCharacteristic(DATA);
            if(control==null||data==null){fail("PMD characteristics missing");return;} enable(control);
        });}
        @Override public void onDescriptorWrite(BluetoothGatt g,BluetoothGattDescriptor d,int status){main.post(()->{
            if(!valid(g))return;if(status!=0){fail("PMD descriptor error: "+status);return;}
            if(d.getCharacteristic().getUuid().equals(CONTROL)){if(!g.readCharacteristic(control))fail("Cannot read PMD capabilities");}
            else {
                // Start ACC, 16 bits, 8 g range, requested sample rate.
                control.setWriteType(BluetoothGattCharacteristic.WRITE_TYPE_DEFAULT);
                control.setValue(new byte[]{2,2,0,1,(byte)hz,0,1,1,16,0,2,1,8,0});
                if(!g.writeCharacteristic(control))fail("Cannot start Polar ACC");
            }
        });}
        @Override public void onCharacteristicRead(BluetoothGatt g,BluetoothGattCharacteristic c,int status){byte[] v=c.getValue();main.post(()->{
            if(!valid(g))return;if(status!=0||v==null||v.length<2||(v[1]&4)==0){fail("Polar ACC not supported");return;}enable(data);
        });}
        @Override public void onCharacteristicWrite(BluetoothGatt g,BluetoothGattCharacteristic c,int status){main.post(()->{if(valid(g)&&status!=0)fail("Polar command write failed: "+status);});}
        @Override public void onCharacteristicChanged(BluetoothGatt g,BluetoothGattCharacteristic c){byte[] v=c.getValue();if(v!=null)receive(g,c,v.clone());}
        @Override public void onCharacteristicChanged(BluetoothGatt g,BluetoothGattCharacteristic c,byte[] v){receive(g,c,v.clone());}
        private void receive(BluetoothGatt g,BluetoothGattCharacteristic c,byte[] v){long arrival=SystemClock.elapsedRealtimeNanos();main.post(()->{
            if(!valid(g))return;
            if(c.getUuid().equals(CONTROL)){
                if(v.length>=5&&(v[0]&255)==240&&v[1]==2&&v[2]==2){if(v[3]!=0){fail("Polar rejected ACC settings: "+(v[3]&255));return;}streaming=true;main.removeCallbacks(timeout);listener.message("Polar ACC connected · "+hz+" Hz");}
            }else if(c.getUuid().equals(DATA)&&streaming) decode(v,arrival);
        });}
    };
    private void decode(byte[] v,long arrival){
        if(v.length<16||(v[0]&63)!=2)return;
        if(v[9]!=1||(v.length-10)%6!=0){fail("Unsupported Polar ACC frame format (raw 16-bit required)");return;}
        ByteBuffer b=ByteBuffer.wrap(v).order(ByteOrder.LITTLE_ENDIAN);b.get();long end=b.getLong();b.get();
        int count=(v.length-10)/6;long period=1_000_000_000L/hz;
        if(end<=previous)return;
        // Map the Polar clock to the phone monotonic clock using lowest observed arrival delay.
        offset=Math.min(offset,arrival-end);
        long first=end-(count-1L)*period;
        for(int i=0;i<count;i++){long t=first+i*period;float[] xyz=new float[3];for(int j=0;j<3;j++)xyz[j]=b.getShort()*0.00980665f;if(t>previous)listener.sample(t+offset,xyz);}
        previous=end;
    }
}
