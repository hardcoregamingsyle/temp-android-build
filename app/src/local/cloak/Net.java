package local.cloak;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.Proxy;
import java.net.Socket;
import java.net.URL;
import java.security.GeneralSecurityException;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.security.cert.Certificate;
import java.security.cert.CertificateException;
import java.security.cert.X509Certificate;
import java.util.ArrayList;
import java.util.List;

import javax.net.ssl.HostnameVerifier;
import javax.net.ssl.HttpsURLConnection;
import javax.net.ssl.SSLContext;
import javax.net.ssl.SSLPeerUnverifiedException;
import javax.net.ssl.SSLSession;
import javax.net.ssl.SSLSocket;
import javax.net.ssl.SSLSocketFactory;
import javax.net.ssl.TrustManager;
import javax.net.ssl.X509TrustManager;

/** Talks to the laptop. Only the one certificate saved at pairing is accepted. */
final class Net {
    interface Progress {
        void percent(int value);
    }

    private final String host;
    private final int port;
    private final String pin;
    private final String token;

    Net(String host, int port, String pin, String token) {
        this.host = host;
        this.port = port;
        this.pin = pin;
        this.token = token;
    }

    static Net from(Prefs prefs) {
        return new Net(prefs.host(), prefs.port(), prefs.pin(), prefs.token());
    }

    // ---- certificate ----

    static String sha256Hex(byte[] data) {
        try {
            byte[] hash = MessageDigest.getInstance("SHA-256").digest(data);
            StringBuilder text = new StringBuilder();
            for (byte b : hash) {
                text.append(Character.forDigit((b >> 4) & 15, 16));
                text.append(Character.forDigit(b & 15, 16));
            }
            return text.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private static SSLSocketFactory factory(TrustManager trust) throws IOException {
        try {
            SSLContext context = SSLContext.getInstance("TLS");
            context.init(null, new TrustManager[] {trust}, null);
            return context.getSocketFactory();
        } catch (GeneralSecurityException e) {
            throw new PlainException("This phone could not start a safe connection.");
        }
    }

    /**
     * Used once, while pairing: reads the certificate the laptop shows, so the owner can
     * compare it. Only the handshake happens here. Nothing secret is sent and the
     * connection is closed at once.
     */
    static String fetchPin(String host, int port) throws IOException {
        final String[] seen = new String[1];
        X509TrustManager lookOnly = new X509TrustManager() {
            @Override
            public void checkClientTrusted(X509Certificate[] chain, String authType)
                    throws CertificateException {
                throw new CertificateException("not used");
            }

            @Override
            public void checkServerTrusted(X509Certificate[] chain, String authType)
                    throws CertificateException {
                if (chain == null || chain.length == 0) {
                    throw new CertificateException("empty");
                }
                seen[0] = sha256Hex(chain[0].getEncoded());
            }

            @Override
            public X509Certificate[] getAcceptedIssuers() {
                return new X509Certificate[0];
            }
        };
        SSLSocketFactory sockets = factory(lookOnly);
        Socket plain = new Socket();
        try {
            plain.connect(new InetSocketAddress(host, port), 10000);
            plain.setSoTimeout(15000);
            SSLSocket secure = (SSLSocket) sockets.createSocket(plain, host, port, true);
            try {
                secure.startHandshake();
            } finally {
                secure.close();
            }
        } finally {
            plain.close();
        }
        if (seen[0] == null) {
            throw new PlainException(PlainException.UNREACHABLE);
        }
        return seen[0];
    }

    private static String factoryPin;
    private static SSLSocketFactory pinnedFactory;

    private static synchronized SSLSocketFactory pinned(final String pin) throws IOException {
        if (pinnedFactory != null && pin.equals(factoryPin)) {
            return pinnedFactory;
        }
        X509TrustManager onlyThatOne = new X509TrustManager() {
            @Override
            public void checkClientTrusted(X509Certificate[] chain, String authType)
                    throws CertificateException {
                throw new CertificateException("not used");
            }

            @Override
            public void checkServerTrusted(X509Certificate[] chain, String authType)
                    throws CertificateException {
                if (chain == null || chain.length == 0
                        || !pin.equals(sha256Hex(chain[0].getEncoded()))) {
                    throw new PlainException.PinMismatch();
                }
            }

            @Override
            public X509Certificate[] getAcceptedIssuers() {
                return new X509Certificate[0];
            }
        };
        pinnedFactory = factory(onlyThatOne);
        factoryPin = pin;
        return pinnedFactory;
    }

    // ---- requests ----

    private HttpsURLConnection open(String method, String path) throws IOException {
        if (pin == null || pin.length() == 0) {
            throw new PlainException("Connect to your laptop first.");
        }
        URL url = new URL("https", host, port, path);
        HttpsURLConnection c = (HttpsURLConnection) url.openConnection(Proxy.NO_PROXY);
        c.setSSLSocketFactory(pinned(pin));
        // The laptop is reached by its number, so the name is not checked.
        // The certificate itself must still be exactly the saved one.
        final String expected = pin;
        c.setHostnameVerifier(new HostnameVerifier() {
            @Override
            public boolean verify(String name, SSLSession session) {
                try {
                    Certificate[] chain = session.getPeerCertificates();
                    return chain.length > 0 && expected.equals(sha256Hex(chain[0].getEncoded()));
                } catch (SSLPeerUnverifiedException e) {
                    return false;
                } catch (CertificateException e) {
                    return false;
                }
            }
        });
        c.setRequestMethod(method);
        c.setConnectTimeout(10000);
        c.setReadTimeout(60000);
        c.setUseCaches(false);
        c.setInstanceFollowRedirects(false);
        c.setRequestProperty("Connection", "close");
        if (token != null && token.length() > 0) {
            c.setRequestProperty("Authorization", "Bearer " + token);
        }
        return c;
    }

    private static String readText(InputStream in) throws IOException {
        if (in == null) {
            return "";
        }
        try {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] buffer = new byte[8192];
            int n;
            while ((n = in.read(buffer)) != -1) {
                out.write(buffer, 0, n);
                if (out.size() > 1024 * 1024) {
                    throw new PlainException("The laptop sent too much.");
                }
            }
            return out.toString("UTF-8");
        } finally {
            in.close();
        }
    }

    private static PlainException failure(HttpsURLConnection c, int status) {
        String said = "";
        try {
            said = new JSONObject(readText(c.getErrorStream())).optString("error", "");
        } catch (IOException ignored) {
            // Fall back to our own words.
        } catch (JSONException ignored) {
            // Fall back to our own words.
        }
        if (said.length() > 120) {
            said = said.substring(0, 120);
        }
        if (status == 401) {
            return new PlainException(status,
                    "The laptop does not know this phone any more. Tap Change laptop.");
        }
        if (status == 403) {
            return new PlainException(status,
                    "That code is wrong or too old. In the Cloak window on your laptop, "
                            + "type the word \"code\" and press Enter to get a new one.");
        }
        if (status == 429) {
            return new PlainException(status,
                    "Too many wrong codes. Make a new code on your laptop.");
        }
        if (status == 413) {
            return new PlainException(status, "That photo is too big.");
        }
        if (said.length() == 0) {
            said = status == 503 ? "The laptop is busy. Try again later."
                    : "The laptop could not do that. Try again.";
        }
        return new PlainException(status, said);
    }

    private static JSONObject json(HttpsURLConnection c, int wanted) throws IOException {
        int status = c.getResponseCode();
        if (status != wanted) {
            throw failure(c, status);
        }
        try {
            return new JSONObject(readText(c.getInputStream()));
        } catch (JSONException e) {
            throw new PlainException("The laptop sent an answer this app does not understand.");
        }
    }

    /** POST /pair. Returns the token. */
    String pair(String code, String device) throws IOException {
        HttpsURLConnection c = open("POST", "/pair");
        try {
            JSONObject body = new JSONObject();
            try {
                body.put("code", code);
                body.put("device", device);
            } catch (JSONException e) {
                throw new PlainException("Something went wrong. Please try again.");
            }
            byte[] bytes = body.toString().getBytes("UTF-8");
            c.setDoOutput(true);
            c.setRequestProperty("Content-Type", "application/json");
            c.setFixedLengthStreamingMode(bytes.length);
            OutputStream out = c.getOutputStream();
            try {
                out.write(bytes);
            } finally {
                out.close();
            }
            String result = json(c, 200).optString("token", "");
            if (result.length() == 0) {
                throw new PlainException("The laptop sent an answer this app does not understand.");
            }
            return result;
        } finally {
            c.disconnect();
        }
    }

    /** POST /jobs with a PNG file as the body. */
    void upload(File png, String level, Progress progress) throws IOException {
        HttpsURLConnection c = open("POST", "/jobs?level=" + level);
        try {
            long total = png.length();
            c.setReadTimeout(180000);
            c.setDoOutput(true);
            c.setRequestProperty("Content-Type", "image/png");
            c.setFixedLengthStreamingMode(total);
            try {
                InputStream in = new FileInputStream(png);
                try {
                    OutputStream out = c.getOutputStream();
                    try {
                        byte[] buffer = new byte[65536];
                        long sent = 0;
                        int last = -1;
                        int n;
                        while ((n = in.read(buffer)) != -1) {
                            out.write(buffer, 0, n);
                            sent += n;
                            int now = (int) (sent * 100 / Math.max(1, total));
                            if (now != last) {
                                last = now;
                                progress.percent(now);
                            }
                        }
                    } finally {
                        out.close();
                    }
                } finally {
                    in.close();
                }
            } catch (IOException broken) {
                // The laptop may have said no before taking the whole photo.
                int early = -1;
                try {
                    early = c.getResponseCode();
                } catch (IOException ignored) {
                    // No answer to read.
                }
                if (early >= 400) {
                    throw failure(c, early);
                }
                throw broken;
            }
            json(c, 201);
        } finally {
            c.disconnect();
        }
    }

    List<Job> jobs() throws IOException {
        HttpsURLConnection c = open("GET", "/jobs");
        try {
            JSONArray array = json(c, 200).getJSONArray("jobs");
            List<Job> list = new ArrayList<Job>();
            for (int i = 0; i < array.length(); i++) {
                list.add(Job.from(array.getJSONObject(i)));
            }
            return list;
        } catch (JSONException e) {
            throw new PlainException("The laptop sent an answer this app does not understand.");
        } finally {
            c.disconnect();
        }
    }

    /** GET /levels: the strengths this laptop can do now. */
    List<String> levels() throws IOException {
        HttpsURLConnection c = open("GET", "/levels");
        try {
            JSONArray array = json(c, 200).getJSONArray("levels");
            List<String> list = new ArrayList<String>();
            for (int i = 0; i < array.length(); i++) {
                String level = array.optString(i, "");
                if (Words.LEVELS.contains(level)) {
                    list.add(level);
                }
            }
            return list;
        } catch (JSONException e) {
            throw new PlainException("The laptop sent an answer this app does not understand.");
        } finally {
            c.disconnect();
        }
    }

    /** GET the finished photo. The caller reads it and then calls disconnect(). */
    HttpsURLConnection result(String id) throws IOException {
        HttpsURLConnection c = open("GET", "/jobs/" + id + "/result");
        boolean ok = false;
        try {
            int status = c.getResponseCode();
            if (status != 200) {
                throw failure(c, status);
            }
            ok = true;
            return c;
        } finally {
            if (!ok) {
                c.disconnect();
            }
        }
    }

    /** DELETE a job. A job that is already gone counts as done. */
    void delete(String id) throws IOException {
        HttpsURLConnection c = open("DELETE", "/jobs/" + id);
        try {
            int status = c.getResponseCode();
            if (status != 204 && status != 404) {
                throw failure(c, status);
            }
        } finally {
            c.disconnect();
        }
    }
}
