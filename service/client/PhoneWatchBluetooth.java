package br.ipqm.fallclient;

import android.content.Context;
import android.util.Log;
import com.google.android.gms.wearable.MessageEvent;
import com.google.android.gms.wearable.Wearable;
import com.google.android.gms.wearable.WearableListenerService;
import org.json.JSONObject;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.BufferedReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.zip.GZIPInputStream;

/** Wear OS Data Layer companion service. Bluetooth is preferred by Google Play Services;
 * Wi-Fi may be selected automatically. This service relays genuine watch windows unchanged.
 * It also lets the watch fetch the same server /status configuration the phone uses.
 */
public class WatchRelayService extends WearableListenerService {
    public static final String CONFIG_REQUEST = "/ipqm/config-request";
    public static final String CONFIG_REPLY = "/ipqm/config-reply";
    public static final String WINDOW = "/ipqm/window-gzip";
    public static final String RESULT = "/ipqm/result";
    private final ExecutorService worker = Executors.newSingleThreadExecutor();

    private String server() {
        return getSharedPreferences("fall_settings", Context.MODE_PRIVATE)
                .getString("server", "http://192.168.1.10:5000").trim().replaceAll("/+$", "");
    }

    private void reply(String node, String path, JSONObject payload) {
        Wearable.getMessageClient(this).sendMessage(node, path,
                payload.toString().getBytes(StandardCharsets.UTF_8))
                .addOnFailureListener(ex -> Log.e("IPqMRelay", "Reply failed", ex));
    }

    private static byte[] unzip(byte[] data) throws Exception {
        try (GZIPInputStream input = new GZIPInputStream(new ByteArrayInputStream(data));
             ByteArrayOutputStream output = new ByteArrayOutputStream()) {
            byte[] buffer = new byte[8192];
            int length;
            while ((length = input.read(buffer)) != -1) {
                output.write(buffer, 0, length);
                if (output.size() > 2_000_000) throw new Exception("Watch window too large");
            }
            return output.toByteArray();
        }
    }

    private static JSONObject request(String endpoint, String method, byte[] content) throws Exception {
        HttpURLConnection connection = (HttpURLConnection) new URL(endpoint).openConnection();
        try {
            connection.setRequestMethod(method);
            connection.setConnectTimeout(4000);
            connection.setReadTimeout(8000);
            if (content != null) {
                connection.setDoOutput(true);
                connection.setRequestProperty("Content-Type", "application/json; charset=utf-8");
                connection.setFixedLengthStreamingMode(content.length);
                try (OutputStream stream = connection.getOutputStream()) { stream.write(content); }
            }
            int status = connection.getResponseCode();
            InputStream in = status < 400 ? connection.getInputStream() : connection.getErrorStream();
            StringBuilder body = new StringBuilder();
            try (BufferedReader reader = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
                String line; while ((line = reader.readLine()) != null) body.append(line);
            }
            JSONObject result = new JSONObject(body.toString());
            result.put("http_status", status);
            return result;
        } finally { connection.disconnect(); }
    }

    @Override public void onMessageReceived(MessageEvent event) {
        final String node = event.getSourceNodeId();
        final String path = event.getPath();
        final byte[] content = event.getData();
        if (!CONFIG_REQUEST.equals(path) && !WINDOW.equals(path)) return;
        worker.execute(() -> {
            JSONObject result = new JSONObject();
            try {
                if (CONFIG_REQUEST.equals(path)) {
                    result = request(server() + "/status", "GET", null);
                    if (result.optInt("http_status") != 200) throw new Exception("Server /status failed");
                    reply(node, CONFIG_REPLY, result);
                } else {
                    byte[] json = unzip(content);
                    JSONObject payload = new JSONObject(new String(json, StandardCharsets.UTF_8));
                    if (!"left".equals(payload.optString("device")) && !"right".equals(payload.optString("device")))
                        throw new Exception("Watch must be assigned left or right");
                    result = request(server() + "/predict", "POST", json);
                    result.put("window_id", payload.optString("window_id"));
                    reply(node, RESULT, result);
                }
            } catch (Exception ex) {
                Log.e("IPqMRelay", "Relay failure", ex);
                try { result.put("relay_error", ex.toString()); } catch (Exception ignored) { }
                reply(node, CONFIG_REQUEST.equals(path) ? CONFIG_REPLY : RESULT, result);
            }
        });
    }

    @Override public void onDestroy() {
        worker.shutdown();
        super.onDestroy();
    }
}
