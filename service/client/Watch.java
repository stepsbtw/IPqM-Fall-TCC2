package br.ipqm.fallclient;

import android.app.Activity;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.content.Context;
import android.content.SharedPreferences;
import android.graphics.Typeface;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.view.WindowManager;
import android.view.View;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;
import com.google.android.gms.wearable.Wearable;
import com.google.android.gms.wearable.Node;
import com.google.android.gms.wearable.MessageEvent;
import java.util.zip.GZIPOutputStream;
import java.io.ByteArrayOutputStream;
import android.text.TextWatcher;
import android.text.Editable;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/** Minimal REAL Android IMU collector: TYPE_ACCELEROMETER + TYPE_GYROSCOPE.
 *
 * Emits timestamp-interpolated real IMU rows at the server-configured frequency, window and stride.
 * Uses event timestamps (not assumed callback timing), linear interpolation,
 * and a wall-clock epoch boundary to approximately align multiple phones.
 * No random or simulated sensor readings are ever generated.
 * This demo records only while its activity is in the foreground.
 */
public class WatchActivity extends Activity implements SensorEventListener, com.google.android.gms.wearable.MessageClient.OnMessageReceivedListener {
    private long periodNs = 20_000_000L;
    private int rows = 100;
    private int targetHz = 50;
    private int periodUs = 20_000;
    private static final long MAX_GAP_NS = 150_000_000L;
    private long strideMs = 1000L;  // obtained from /status before collecting

    private SensorManager sensors;
    private Sensor accelerometer, gyroscope;
    private final ArrayList<Point> accPoints = new ArrayList<>();
    private final ArrayList<Point> gyroPoints = new ArrayList<>();
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final ExecutorService network = Executors.newSingleThreadExecutor();
    private final AtomicBoolean uploading = new AtomicBoolean(false);

    private EditText serverInput;
    private Spinner roleInput;
    private TextView status, details;
    private Button toggle;
    private boolean recording = false;
    private long lastWindowEndMs = -1;
    private int sent = 0;
    private final String[] devices = {"left", "right"};
    private final String[] transports = {"Direct Wi-Fi", "Phone relay (Data Layer / Bluetooth preferred)"};
    private Spinner transportInput;
    private String relayNodeId;
    private boolean relayMode = false;
    private String relayError = "";
    private int queued = 0;

    private static class Point {
        final long timestamp;
        final float[] v;
        Point(long timestamp, float[] v) { this.timestamp = timestamp; this.v = v; }
    }

    private final Runnable clock = new Runnable() {
        @Override public void run() {
            if (!recording) return;
            attemptWindow();
            handler.postDelayed(this, 200);
        }
    };

    @Override public void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        sensors = (SensorManager) getSystemService(Context.SENSOR_SERVICE);
        accelerometer = sensors.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        gyroscope = sensors.getDefaultSensor(Sensor.TYPE_GYROSCOPE);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = dp(10);
        root.setPadding(pad, pad, pad, pad);
        ScrollView scroll = new ScrollView(this);
        scroll.addView(root);
        setContentView(scroll);

        TextView title = new TextView(this);
        title.setText("IPqM-Fall · Galaxy Watch 4");
        title.setTextSize(22);
        title.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        root.addView(title);

        TextView intro = new TextView(this);
        intro.setText("Real watch accelerometer + gyroscope. Choose direct Wi-Fi or paired-phone relay. Keep the watch app open while recording.");
        intro.setPadding(0, dp(8), 0, dp(14));
        root.addView(intro);

        TextView relayHelp = new TextView(this);
        relayHelp.setText("Galaxy Watch 4 relay: install the companion watch app, pair it to this phone, and choose Bluetooth relay on the watch. Set the server IP here; you do not need to start phone sensor recording for relay to work. Keep phone network access available.");
        root.addView(relayHelp);

        addLabel(root, "Python server address");
        serverInput = new EditText(this);
        serverInput.setSingleLine(true);
        serverInput.setTextSize(16);
        serverInput.setHint("http://192.168.1.10:5000");
        root.addView(serverInput);

        addLabel(root, "Connection mode");
        transportInput = new Spinner(this);
        ArrayAdapter<String> ta = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, transports);
        ta.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        transportInput.setAdapter(ta);
        root.addView(transportInput);
        addLabel(root, "Watch wrist");
        roleInput = new Spinner(this);
        ArrayAdapter<String> adapter = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, devices);
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        roleInput.setAdapter(adapter);
        root.addView(roleInput);

        toggle = new Button(this);
        toggle.setText("START REAL SENSOR STREAM");
        root.addView(toggle);
        toggle.setOnClickListener(v -> { if (recording) stop(); else start(); });

        status = new TextView(this);
        status.setTextSize(18);
        status.setPadding(0, dp(16), 0, dp(6));
        root.addView(status);
        details = new TextView(this);
        root.addView(details);

        SharedPreferences prefs = getSharedPreferences("fall_settings", MODE_PRIVATE);
        serverInput.setText(prefs.getString("server", "http://192.168.1.10:5000"));
        roleInput.setSelection(prefs.getInt("role", 0));
        transportInput.setSelection(prefs.getInt("transport", 0));
        Wearable.getMessageClient(this).addListener(this);
        serverInput.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int start, int count, int after) { }
            @Override public void onTextChanged(CharSequence s, int start, int before, int count) {
                getSharedPreferences("fall_settings", MODE_PRIVATE).edit().putString("server", s.toString().trim()).apply();
            }
            @Override public void afterTextChanged(Editable e) { }
        });
        status.setText("Stopped");
        details.setText("No simulated readings.\n"
                + "Watch clients can now supply left/right via Wi-Fi or paired-phone relay.\n"
                + "A chest-only deployment model can work with a single phone.");
        if (accelerometer == null || gyroscope == null) {
            status.setText("This device lacks an accelerometer or gyroscope.");
            toggle.setEnabled(false);
        }
    }

    private int dp(float value) {
        return (int) (getResources().getDisplayMetrics().density * value + 0.5f);
    }

    private void addLabel(LinearLayout root, String text) {
        TextView view = new TextView(this);
        view.setText(text);
        view.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        view.setPadding(0, dp(10), 0, dp(4));
        root.addView(view);
    }

    private void start() {
        String base = serverInput.getText().toString().trim().replaceAll("/+$", "");
        if (!(base.startsWith("http://") || base.startsWith("https://"))) {
            status.setText("Server address must start with http:// or https://");
            return;
        }
        final String selectedRole = devices[roleInput.getSelectedItemPosition()];
        toggle.setEnabled(false);
        relayMode = transportInput.getSelectedItemPosition() == 1;
        status.setText(relayMode ? "Finding paired phone…" : "Reading configuration from server over Wi-Fi…");
        if (relayMode) {
            Wearable.getNodeClient(this).getConnectedNodes()
                    .addOnSuccessListener(nodes -> {
                        if (nodes.isEmpty()) {
                            toggle.setEnabled(true);
                            status.setText("No connected phone node. Check pairing and phone app installation.");
                            return;
                        }
                        Node node = nodes.get(0);
                        relayNodeId = node.getId();
                        Wearable.getMessageClient(this).sendMessage(relayNodeId,
                                "/ipqm/config-request", new byte[0])
                                .addOnFailureListener(ex -> runOnUiThread(() -> {
                                    toggle.setEnabled(true);
                                    status.setText("Config request failed: " + ex.getMessage());
                                }));
                    })
                    .addOnFailureListener(ex -> {
                        toggle.setEnabled(true);
                        status.setText("Phone discovery failed: " + ex.getMessage());
                    });
            return;
        }
        network.execute(() -> {
            HttpURLConnection conn = null;
            try {
                conn = (HttpURLConnection) new URL(base + "/status").openConnection();
                conn.setConnectTimeout(3000);
                conn.setReadTimeout(5000);
                if (conn.getResponseCode() != 200) throw new Exception("Server health unavailable");
                StringBuilder body = new StringBuilder();
                try (BufferedReader reader = new BufferedReader(new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8))) {
                    String line; while ((line = reader.readLine()) != null) body.append(line);
                }
                applyHealth(new JSONObject(body.toString()));
            } catch (Exception ex) {
                runOnUiThread(() -> {
                    toggle.setEnabled(true);
                    status.setText("Could not start: " + ex.getMessage());
                });
            } finally { if (conn != null) conn.disconnect(); }
        });
    }

    private void applyHealth(JSONObject health) throws Exception {
                int hz = health.getInt("hz");
                int rows = health.getInt("samples_per_device");
                long stride = health.getLong("stride_ms");
                String role = devices[roleInput.getSelectedItemPosition()];
                JSONArray required = health.getJSONArray("required_devices");
                boolean needed = false;
                for (int i=0; i<required.length(); i++) if (role.equals(required.getString(i))) needed = true;
                if (!needed) throw new Exception("Model does not use device: " + role + "; required: " + required);
                if (hz != 25 && hz != 50 && hz != 100 && hz != 200) throw new Exception("Unsupported server frequency: " + hz);
                if (rows < 2 || rows > 2000 || rows % hz != 0) throw new Exception("Unsupported window: " + rows + " samples at " + hz + " Hz");
                if (stride != 250 && stride != 500 && stride != 1000 && stride != 2000 && stride != 5000)
                    throw new Exception("Unsupported server stride: " + stride);
                runOnUiThread(() -> {
                    strideMs = stride;
                    targetHz = hz;
                    this.rows = rows;
                    periodNs = 1_000_000_000L / hz;
                    periodUs = 1_000_000 / hz;
                    toggle.setEnabled(true);
                    startCapture();
                });
    }

    @Override public void onMessageReceived(MessageEvent event) {
        if ("/ipqm/config-reply".equals(event.getPath())) {
            try {
                JSONObject health = new JSONObject(new String(event.getData(), StandardCharsets.UTF_8));
                if (health.has("relay_error")) throw new Exception(health.getString("relay_error"));
                if (health.optInt("http_status") != 200) throw new Exception("Phone cannot reach server");
                applyHealth(health);
            } catch (Exception ex) {
                runOnUiThread(() -> {
                    toggle.setEnabled(true);
                    status.setText("Relay configuration failed: " + ex.getMessage());
                });
            }
        } else if ("/ipqm/result".equals(event.getPath())) {
            try {
                JSONObject result = new JSONObject(new String(event.getData(), StandardCharsets.UTF_8));
                runOnUiThread(() -> {
                    if (!recording) return;
                    if (result.has("relay_error")) {
                        status.setText("Relay failed");
                        details.setText(result.optString("relay_error"));
                    } else if (result.optInt("http_status") == 202) {
                        status.setText("Watch window relayed; awaiting other devices");
                        details.setText("Missing: " + result.optJSONArray("missing"));
                    } else if (result.optInt("http_status") == 200) {
                        status.setText("Prediction: " + result.optString("prediction"));
                        details.setText("P(fall): " + String.format(Locale.US,"%.1f%%",100 * result.optDouble("fall_probability")));
                    } else {
                        status.setText("Server returned " + result.optInt("http_status"));
                        details.setText(result.optString("error"));
                    }
                });
            } catch (Exception ignored) { }
        }
    }

    private static byte[] gzip(byte[] raw) throws Exception {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        try (GZIPOutputStream zip = new GZIPOutputStream(out)) { zip.write(raw); }
        return out.toByteArray();
    }

    private void startCapture() {
        String base = serverInput.getText().toString().trim();
        if (!(base.startsWith("http://") || base.startsWith("https://"))) {
            status.setText("Server address must start with http:// or https://");
            return;
        }
        SharedPreferences.Editor edit = getSharedPreferences("fall_settings", MODE_PRIVATE).edit();
        edit.putString("server", base);
        edit.putInt("role", roleInput.getSelectedItemPosition());
        edit.putInt("transport", transportInput.getSelectedItemPosition());
        edit.apply();

        accPoints.clear();
        gyroPoints.clear();
        lastWindowEndMs = -1;
        sent = 0;
        uploading.set(false);
        boolean accOk = sensors.registerListener(this, accelerometer, periodUs);
        boolean gyroOk = sensors.registerListener(this, gyroscope, periodUs);
        if (!accOk || !gyroOk) {
            sensors.unregisterListener(this);
            status.setText("Unable to register both IMU sensors.");
            return;
        }
        recording = true;
        serverInput.setEnabled(false);
        roleInput.setEnabled(false);
        transportInput.setEnabled(false);
        toggle.setText("STOP");
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        status.setText("Recording real IMU data… " + (rows / (double) targetHz) + " s / " + targetHz + " Hz / " + (strideMs / 1000.0) + " s stride");
        handler.post(clock);
    }

    private void stop() {
        recording = false;
        handler.removeCallbacks(clock);
        sensors.unregisterListener(this);
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        if (serverInput != null) serverInput.setEnabled(true);
        if (roleInput != null) roleInput.setEnabled(true);
        if (transportInput != null) transportInput.setEnabled(true);
        if (toggle != null) toggle.setText("START REAL SENSOR STREAM");
        if (status != null) status.setText("Stopped (sent " + sent + " windows)");
    }

    @Override protected void onPause() {
        super.onPause();
        if (recording) stop(); // Foreground-only demo; no background service
    }

    @Override protected void onDestroy() {
        stop();
        network.shutdownNow();
        Wearable.getMessageClient(this).removeListener(this);
        super.onDestroy();
    }

    @Override public void onSensorChanged(SensorEvent event) {
        if (!recording) return;
        ArrayList<Point> target;
        if (event.sensor.getType() == Sensor.TYPE_ACCELEROMETER) target = accPoints;
        else if (event.sensor.getType() == Sensor.TYPE_GYROSCOPE) target = gyroPoints;
        else return;
        if (!target.isEmpty() && event.timestamp <= target.get(target.size() - 1).timestamp) return;
        target.add(new Point(event.timestamp, event.values.clone()));
        long oldest = event.timestamp - (long)((rows / (double)targetHz + 2.0) * 1_000_000_000L);
        while (target.size() > 2 && target.get(1).timestamp < oldest) target.remove(0);
    }

    @Override public void onAccuracyChanged(Sensor sensor, int accuracy) { }

    /** Resample true timestamped readings with linear interpolation; no extrapolation. */
    private float[][] interpolate(ArrayList<Point> src, long firstTs) {
        if (src.size() < 2) return null;
        long lastTs = firstTs + (rows-1L)*periodNs;
        if (src.get(0).timestamp > firstTs || src.get(src.size()-1).timestamp < lastTs) return null;
        float[][] result = new float[rows][3];
        int pos = 0;
        for (int i=0; i<rows; ++i) {
            long target = firstTs + i*periodNs;
            while (pos + 2 < src.size() && src.get(pos+1).timestamp < target) ++pos;
            Point a = src.get(pos), b = src.get(pos+1);
            long gap = b.timestamp - a.timestamp;
            if (gap <= 0L || gap > MAX_GAP_NS) return null;
            float alpha = (float)((double)(target-a.timestamp) / (double)gap);
            if (alpha < 0f || alpha > 1f) return null;
            for (int axis=0; axis<3; ++axis) result[i][axis] = a.v[axis] + alpha*(b.v[axis]-a.v[axis]);
        }
        return result;
    }

    private void attemptWindow() {
        if (uploading.get()) return;
        // Schedule on server-configured epoch-aligned stride boundaries.
        // End boundary is at least 150 ms in the past to allow sensor arrivals.
        long nowWall = System.currentTimeMillis();
        long nowMono = SystemClock.elapsedRealtimeNanos();
        long endWall = ((nowWall - 150L) / strideMs) * strideMs;
        if (endWall == lastWindowEndMs) return;
        long endMono = nowMono + (endWall - nowWall)*1_000_000L;
        long firstTs = endMono - rows*periodNs;
        float[][] acc = interpolate(accPoints, firstTs);
        float[][] gyro = interpolate(gyroPoints, firstTs);
        if (acc == null || gyro == null) {
            status.setText("Collecting " + (rows / (double)targetHz) + " seconds of usable accel + gyro data…");
            return;
        }
        JSONArray samples = new JSONArray();
        try {
            for (int i=0; i<rows; ++i) {
                JSONArray row = new JSONArray();
                for (int j=0; j<3; ++j) row.put((double)acc[i][j]);
                for (int j=0; j<3; ++j) row.put((double)gyro[i][j]);
                samples.put(row);
            }
            JSONObject payload = new JSONObject();
            payload.put("device", devices[roleInput.getSelectedItemPosition()]);
            payload.put("window_id", Long.toString(endWall));
            payload.put("samples", samples);
            payload.put("hz", targetHz);
            payload.put("window_samples", rows);
            lastWindowEndMs = endWall;
            String baseUrl = serverInput.getText().toString().trim().replaceAll("/+$", "");
            if (uploading.compareAndSet(false, true)) {
                if (relayMode) {
                    network.execute(() -> sendRelayWindow(payload));
                } else {
                    network.execute(() -> postWindow(baseUrl + "/predict", payload));
                }
            }
        } catch (Exception ex) {
            status.setText("JSON error: " + ex.getMessage());
        }
    }

    private void sendRelayWindow(JSONObject payload) {
        try {
            if (relayNodeId == null) throw new Exception("No paired phone node");
            byte[] bytes = gzip(payload.toString().getBytes(StandardCharsets.UTF_8));
            if (bytes.length >= 100_000) throw new Exception("Compressed watch window exceeds Data Layer message size. Use direct Wi-Fi or a smaller window.");
            Wearable.getMessageClient(this).sendMessage(relayNodeId,
                    "/ipqm/window-gzip", bytes)
                    .addOnSuccessListener(id -> runOnUiThread(() -> {
                        sent++;
                        if (recording) status.setText("Relayed window " + sent + " (queued for delivery)");
                    }))
                    .addOnFailureListener(ex -> runOnUiThread(() -> {
                        if (recording) {
                            status.setText("Watch relay failed");
                            details.setText(ex.toString());
                        }
                    }))
                    .addOnCompleteListener(task -> uploading.set(false));
        } catch (Exception ex) {
            uploading.set(false);
            runOnUiThread(() -> {
                if (recording) { status.setText("Watch relay failed"); details.setText(ex.toString()); }
            });
        }
    }

    private void postWindow(String endpoint, JSONObject payload) {
        HttpURLConnection connection = null;
        try {
            connection = (HttpURLConnection) new URL(endpoint).openConnection();
            connection.setRequestMethod("POST");
            connection.setConnectTimeout(3000);
            connection.setReadTimeout(5000);
            connection.setDoOutput(true);
            connection.setRequestProperty("Content-Type", "application/json; charset=utf-8");
            byte[] body = payload.toString().getBytes(StandardCharsets.UTF_8);
            connection.setFixedLengthStreamingMode(body.length);
            try (OutputStream out = connection.getOutputStream()) { out.write(body); }
            int statusCode = connection.getResponseCode();
            InputStream stream = statusCode < 400 ? connection.getInputStream() : connection.getErrorStream();
            StringBuilder response = new StringBuilder();
            try (BufferedReader reader = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8))) {
                String line;
                while ((line = reader.readLine()) != null) response.append(line);
            }
            JSONObject json = new JSONObject(response.toString());
            runOnUiThread(() -> {
                sent++;
                if (!recording) return;
                if (statusCode == 202) {
                    status.setText("Sent real window " + sent + " · waiting for other devices");
                    details.setText("Received: " + json.optJSONArray("received")
                        + "\nMissing: " + json.optJSONArray("missing")
                        + "\nWindow: " + payload.optString("window_id"));
                } else if (statusCode == 200) {
                    String prediction = json.optString("prediction", "?");
                    double probability = json.optDouble("fall_probability", 0);
                    status.setText("Prediction: " + prediction.toUpperCase(Locale.US));
                    details.setText(String.format(Locale.US,
                        "P(fall): %.1f%%\nWindows sent: %d\nDevices: %s",
                        100*probability, sent, json.optJSONArray("devices")));
                } else {
                    status.setText("Server error (HTTP " + statusCode + ")");
                    details.setText(json.optString("error", response.toString()));
                }
            });
        } catch (Exception ex) {
            runOnUiThread(() -> {
                if (recording) {
                    status.setText("Cannot reach server");
                    details.setText(ex.toString() + "\nCheck PC IP, Wi-Fi, firewall, and server console.");
                }
            });
        } finally {
            if (connection != null) connection.disconnect();
            uploading.set(false);
        }
    }
}
