package br.ipqm.fallclient;

import android.content.Context;
import com.google.android.gms.tasks.Tasks;
import com.google.android.gms.wearable.*;
import java.io.*;
import java.net.*;
import java.util.concurrent.TimeUnit;

final class Transport {
    static final String PATH="/ipqm/window", CAPABILITY="ipqm_phone";
    static void http(String base,byte[] body)throws Exception{
        HttpURLConnection c=(HttpURLConnection)new URL(base+"/stream").openConnection();
        try{c.setRequestMethod("POST");c.setConnectTimeout(2000);c.setReadTimeout(2000);c.setDoOutput(true);c.setRequestProperty("Content-Type","application/json");c.setFixedLengthStreamingMode(body.length);try(OutputStream out=c.getOutputStream()){out.write(body);}int status=c.getResponseCode();if(status<200||status>=300)throw new IOException("HTTP "+status);try(InputStream in=c.getInputStream()){byte[] b=new byte[1024];while(in.read(b)!=-1){}}}finally{c.disconnect();}
    }
    static void phone(Context ctx,byte[] data)throws Exception{
        CapabilityInfo info=Tasks.await(Wearable.getCapabilityClient(ctx).getCapability(CAPABILITY,CapabilityClient.FILTER_REACHABLE),2,TimeUnit.SECONDS);
        Node phone=null;
        for(Node n:info.getNodes())if(n.isNearby()){if(phone!=null)throw new IOException("Multiple nearby phones");phone=n;}
        if(phone==null)throw new IOException("No nearby IPqM phone");
        Tasks.await(Wearable.getMessageClient(ctx).sendMessage(phone.getId(),PATH,data),2,TimeUnit.SECONDS);
    }
}
