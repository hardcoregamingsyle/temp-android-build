package local.cloak;

import android.content.Context;
import android.content.SharedPreferences;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.List;

/** Everything the app remembers. */
final class Prefs {
    private static final int HISTORY_SIZE = 20;
    private static final int SEEN_SIZE = 1000;
    private static final Object LOCK = new Object(); // two threads may finish a photo at once

    private final SharedPreferences store;

    Prefs(Context context) {
        store = context.getApplicationContext()
                .getSharedPreferences("cloak", Context.MODE_PRIVATE);
    }

    /** Version 0.2 worked through a laptop. What it kept for that is no longer needed. */
    boolean forgetLaptop() {
        if (!store.contains("level") && !store.contains("token") && !store.contains("saved")) {
            return false;
        }
        store.edit().remove("host").remove("port").remove("pin").remove("token")
                .remove("offered").remove("saved").remove("level").commit();
        return true;
    }

    // ---- strength ----

    String strength() {
        return store.getString("strength", "normal");
    }

    void setStrength(String name) {
        store.edit().putString("strength", name).apply();
    }

    /** Times the noise the network was taught with. */
    float loudness() {
        String name = strength();
        return "gentle".equals(name) ? 0.7f : "strong".equals(name) ? 1.4f : 1.0f;
    }

    // ---- new camera photos ----

    /** Since when (in seconds) new camera photos are protected by themselves; 0 = they are not. */
    long since() {
        return store.getLong("since", 0);
    }

    void setSince(long seconds) {
        store.edit().putLong("since", seconds).commit();
    }

    boolean isSeen(long id) {
        return (store.getString("seen", ",")).contains("," + id + ",");
    }

    /** Remembers a camera photo as dealt with; only the newest ones are kept. */
    void addSeen(long id) {
        synchronized (LOCK) {
            String[] old = store.getString("seen", ",").split(",");
            StringBuilder text = new StringBuilder(",");
            for (int i = Math.max(0, old.length - SEEN_SIZE); i < old.length; i++) {
                if (old[i].length() > 0) {
                    text.append(old[i]).append(',');
                }
            }
            store.edit().putString("seen", text.append(id).append(',').toString()).commit();
        }
    }

    /** How often work on this photo was begun; only the last photo is remembered. */
    int tries(long id) {
        return store.getLong("tried", 0) == id ? store.getInt("tries", 0) : 0;
    }

    void addTry(long id) {
        int next = tries(id) + 1;
        store.edit().putLong("tried", id).putInt("tries", next).commit();
    }

    // ---- messages ----

    boolean askedForNotifications() {
        return store.getBoolean("askedNotify", false);
    }

    void setAskedForNotifications() {
        store.edit().putBoolean("askedNotify", true).apply();
    }

    // ---- what was made ----

    void addMade(Made made) {
        synchronized (LOCK) {
            JSONArray next = new JSONArray();
            try {
                JSONObject entry = new JSONObject();
                entry.put("uri", made.uri);
                entry.put("created", made.created);
                next.put(entry);
                JSONArray old = new JSONArray(store.getString("history", "[]"));
                for (int i = 0; i < old.length() && next.length() < HISTORY_SIZE; i++) {
                    next.put(old.getJSONObject(i));
                }
            } catch (JSONException ignored) {
                // A broken history only loses old lines on the screen.
            }
            store.edit().putString("history", next.toString()).commit();
        }
    }

    /** The photos protected last, newest first. */
    List<Made> made() {
        List<Made> list = new ArrayList<Made>();
        try {
            JSONArray array = new JSONArray(store.getString("history", "[]"));
            for (int i = 0; i < array.length(); i++) {
                JSONObject entry = array.getJSONObject(i);
                list.add(new Made(entry.optString("uri", ""), entry.optLong("created", 0)));
            }
        } catch (JSONException ignored) {
            // Show what could be read.
        }
        return list;
    }

    /** A protected photo: where it is, and when it was made (in seconds). */
    static final class Made {
        final String uri;
        final long created;

        Made(String uri, long created) {
            this.uri = uri;
            this.created = created;
        }
    }
}
