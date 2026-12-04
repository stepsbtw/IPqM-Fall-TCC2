package br.ipqm.fallclient;

import android.app.Activity;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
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
public class MainActivity extends Activity implements SensorEventListener {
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
    private Spinner roleInput, sourceInput;
    private EditText polarId;
    private PolarH10 polar;
    private boolean polarMode, starting;
    private TextView status, details;
    private Button toggle;
    private boolean recording = false;
    private long lastWindowEndMs = -1;
    private int sent = 0;
    private final String[] devices = {"chest", "left", "right"};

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
        int pad = dp(18);
        root.setPadding(pad, pad, pad, pad);
        ScrollView scroll = new ScrollView(this);
        scroll.addView(root);
        setContentView(scroll);

        TextView title = new TextView(this);
        title.setText("IPqM-Fall · Android IMU");
        title.setTextSize(22);
        title.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        root.addView(title);

        TextView intro = new TextView(this);
        intro.setText("Real accelerometer + gyroscope. Window and stride are read from the server. Keep the app open while recording.");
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

        addLabel(root, "Where is THIS device worn?");
        roleInput = new Spinner(this);
        ArrayAdapter<String> adapter = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, devices);
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        roleInput.setAdapter(adapter);
        root.addView(roleInput);

        addLabel(root, "Sensor source");
        sourceInput = new Spinner(this);
        sourceInput.setAdapter(new ArrayAdapter<String>(this, android.R.layout.simple_spinner_dropdown_item,
                new String[]{"Phone accelerometer + gyroscope", "Polar H10 Bluetooth (ACC only)"}));
        root.addView(sourceInput);
        addLabel(root, "Polar H10 ID (optional; blank = first H10 found)");
        polarId = new EditText(this); polarId.setSingleLine(true); root.addView(polarId);

        Button dashboardButton = new Button(this);
        dashboardButton.setText("OPEN HTML DASHBOARD");
        root.addView(dashboardButton);
        dashboardButton.setOnClickListener(v -> {
            String address = serverInput.getText().toString().trim();
            if (address.isEmpty()) {
                status.setText("Enter the Python server address first.");
                return;
            }
            if (!address.startsWith("http://") && !address.startsWith("https://"))
                address = "http://" + address;
            try {
                startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(address)));
            } catch (Exception e) {
                status.setText("Cannot open dashboard: " + e.getMessage());
            }
        });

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
        polarMode = sourceInput.getSelectedItemPosition() == 1;
        if (polarMode) {
            String[] perms = android.os.Build.VERSION.SDK_INT >= 31 ? new String[]{android.Manifest.permission.BLUETOOTH_SCAN, android.Manifest.permission.BLUETOOTH_CONNECT} : new String[]{android.Manifest.permission.ACCESS_FINE_LOCATION};
            ArrayList<String> missing = new ArrayList<>();
            for(String permission:perms) if(checkSelfPermission(permission)!=android.content.pm.PackageManager.PERMISSION_GRANTED) missing.add(permission);
            if(!missing.isEmpty()){requestPermissions(missing.toArray(new String[0]),71);return;}
            roleInput.setSelection(0);
        } else if(accelerometer==null || gyroscope==null){status.setText("Phone IMU unavailable");return;}

        String base = serverInput.getText().toString().trim().replaceAll("/+$", "");
        if (!(base.startsWith("http://") || base.startsWith("https://"))) {
            status.setText("Server address must start with http:// or https://");
            return;
        }
        final String selectedRole = devices[roleInput.getSelectedItemPosition()];
        starting=true;
        sourceInput.setEnabled(false); roleInput.setEnabled(false); polarId.setEnabled(false); serverInput.setEnabled(false);
        toggle.setEnabled(false);
        status.setText("Reading inference configuration from server…");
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
                JSONObject health = new JSONObject(body.toString());
                int hz = health.getInt("hz");
                int rows = health.getInt("samples_per_device");
                long stride = health.getLong("stride_ms");
                String role = selectedRole;
                JSONArray required = health.getJSONArray("required_devices");
                boolean needed = false;
                for (int i=0; i<required.length(); i++) if (role.equals(required.getString(i))) needed = true;
                if (!needed && !polarMode) throw new Exception("Model does not use device: " + role + "; required: " + required);
                if (hz != 25 && hz != 50 && hz != 100 && hz != 200) throw new Exception("Unsupported server frequency: " + hz);
                if (rows < 2 || rows > 2000 || rows % hz != 0) throw new Exception("Unsupported window: " + rows + " samples at " + hz + " Hz");
                if (stride != 250 && stride != 500 && stride != 1000 && stride != 2000 && stride != 5000)
                    throw new Exception("Unsupported server stride: " + stride);
                runOnUiThread(() -> {
                    if (!starting) return;
                    starting=false;
                    strideMs = stride;
                    targetHz = hz;
                    this.rows = rows;
                    periodNs = 1_000_000_000L / hz;
                    periodUs = 1_000_000 / hz;
                    toggle.setEnabled(true);
                    startCapture();
                });
            } catch (Exception ex) {
                runOnUiThread(() -> {
                    if(!starting)return;
                    stop();
                    status.setText("Could not start: " + ex.getMessage());
                });
            } finally { if (conn != null) conn.disconnect(); }
        });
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
        edit.apply();

        accPoints.clear();
        gyroPoints.clear();
        lastWindowEndMs = -1;
        sent = 0;
        uploading.set(false);
        boolean accOk = polarMode || sensors.registerListener(this, accelerometer, periodUs);
        boolean gyroOk = polarMode || sensors.registerListener(this, gyroscope, periodUs);
        if (!accOk || !gyroOk) {
            stop();
            status.setText("Unable to register both IMU sensors.");
            return;
        }
        recording = true;
        serverInput.setEnabled(false);
        roleInput.setEnabled(false);
        toggle.setText("STOP");
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        status.setText("Recording real IMU data… " + (rows / (double) targetHz) + " s / " + targetHz + " Hz / " + (strideMs / 1000.0) + " s stride");
        if(polarMode){
            polar = new PolarH10(this,targetHz,polarId.getText().toString(),new PolarH10.Listener(){
                public void message(String message){if(recording)status.setText(message);}
                public void sample(long timestamp,float[] xyz){if(recording)addPoint(accPoints,timestamp,xyz);}
                public void error(String message){stop();status.setText(message);}
            });
            polar.start();
        }
        handler.post(clock);
    }

    private void stop() {
        recording = false; starting=false;
        if(polar!=null){polar.close();polar=null;}
        if(sourceInput!=null)sourceInput.setEnabled(true); if(polarId!=null)polarId.setEnabled(true);
        if(toggle!=null)toggle.setEnabled(true);
        handler.removeCallbacks(clock);
        sensors.unregisterListener(this);
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        if (serverInput != null) serverInput.setEnabled(true);
        if (roleInput != null) roleInput.setEnabled(true);
        if (toggle != null) toggle.setText("START REAL SENSOR STREAM");
        if (status != null) status.setText("Stopped (sent " + sent + " windows)");
    }

    @Override protected void onPause() {
        super.onPause();
        if (recording || starting) stop(); // Foreground-only demo; no background service
    }

    @Override protected void onDestroy() {
        stop();
        network.shutdownNow();
        super.onDestroy();
    }

    @Override public void onRequestPermissionsResult(int requestCode,String[] permissions,int[] results){
        super.onRequestPermissionsResult(requestCode,permissions,results);
        if(requestCode==71){for(int result:results)if(result!=android.content.pm.PackageManager.PERMISSION_GRANTED){status.setText("Bluetooth permission denied");return;}if(results.length>0)start();}
    }
    @Override public void onSensorChanged(SensorEvent event) {
        if (!recording || polarMode) return;
        ArrayList<Point> target;
        if (event.sensor.getType() == Sensor.TYPE_ACCELEROMETER) target = accPoints;
        else if (event.sensor.getType() == Sensor.TYPE_GYROSCOPE) target = gyroPoints;
        else return;
        addPoint(target,event.timestamp,event.values.clone());
    }
    private void addPoint(ArrayList<Point> target,long timestamp,float[] values){
        if (!target.isEmpty() && timestamp <= target.get(target.size() - 1).timestamp) return;
        target.add(new Point(timestamp, values));
        long oldest = timestamp - (long)((rows / (double)targetHz + 2.0) * 1_000_000_000L);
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
        long endWall = ((nowWall - (polarMode ? 1000L : 150L)) / strideMs) * strideMs;
        if (endWall == lastWindowEndMs) return;
        long endMono = nowMono + (endWall - nowWall)*1_000_000L;
        long firstTs = endMono - rows*periodNs;
        float[][] acc = interpolate(accPoints, firstTs);
        float[][] gyro = polarMode ? null : interpolate(gyroPoints, firstTs);
        if (acc == null || (!polarMode && gyro == null)) {
            if(!polarMode || !accPoints.isEmpty())status.setText("Collecting " + (rows / (double)targetHz) + " seconds of usable " + (polarMode ? "Polar ACC" : "accel + gyro") + " data…");
            return;
        }
        JSONArray samples = new JSONArray();
        try {
            for (int i=0; i<rows; ++i) {
                JSONArray row = new JSONArray();
                for (int j=0; j<3; ++j) row.put((double)acc[i][j]);
                if(!polarMode)for (int j=0; j<3; ++j) row.put((double)gyro[i][j]);
                samples.put(row);
            }
            JSONObject payload = new JSONObject();
            payload.put("device", devices[roleInput.getSelectedItemPosition()]);
            if(polarMode)payload.put("source","polar_h10");
            payload.put("window_id", Long.toString(endWall));
            payload.put("samples", samples);
            payload.put("hz", targetHz);
            payload.put("window_samples", rows);
            lastWindowEndMs = endWall;
            String baseUrl = serverInput.getText().toString().trim().replaceAll("/+$", "");
            if (uploading.compareAndSet(false, true)) {
                String endpoint=baseUrl+(polarMode ? "/polar" : "/predict");
                network.execute(() -> postWindow(endpoint, payload));
            }
        } catch (Exception ex) {
            status.setText("JSON error: " + ex.getMessage());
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
                if (statusCode == 200 && json.optString("status").equals("telemetry_only")) {
                    status.setText("Polar ACC sent · window " + sent);
                    details.setText("Server received " + json.optInt("samples") + " samples. No prediction: current model requires gyro.");
                } else if (statusCode == 202) {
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
