package local.cloak;

import android.content.Context;
import android.content.SharedPreferences;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/** Everything the app remembers. */
final class Prefs {
    private static final int HISTORY_SIZE = 10;

    private final SharedPreferences store;

    Prefs(Context context) {
        store = context.getApplicationContext()
                .getSharedPreferences("cloak", Context.MODE_PRIVATE);
    }

    String host() {
        return store.getString("host", "");
    }

    int port() {
        return store.getInt("port", 8443);
    }

    String pin() {
        return store.getString("pin", "");
    }

    String token() {
        return store.getString("token", "");
    }

    boolean paired() {
        return host().length() > 0 && pin().length() > 0 && token().length() > 0;
    }

    void savePairing(String host, int port, String pin, String token) {
        store.edit().putString("host", host).putInt("port", port)
                .putString("pin", pin).putString("token", token).commit();
    }

    void forgetPairing() {
        store.edit().remove("host").remove("port").remove("pin").remove("token")
                .remove("offered").commit();
    }

    String level() {
        return store.getString("level", "strong");
    }

    void setLevel(String level) {
        store.edit().putString("level", level).apply();
    }

    /** Can this laptop do that strength? Yes for all until it has said which it can do. */
    boolean offers(String level) {
        String offered = store.getString("offered", "");
        return offered.length() == 0 || Arrays.asList(offered.split(",")).contains(level);
    }

    void setOffered(List<String> levels) {
        StringBuilder text = new StringBuilder();
        for (String level : levels) {
            text.append(text.length() == 0 ? "" : ",").append(level);
        }
        if (!text.toString().equals(store.getString("offered", ""))) {
            store.edit().putString("offered", text.toString()).apply();
        }
    }

    /** The strength to use: the picked one, or the gentlest one the laptop can do. */
    String usableLevel() {
        String picked = level();
        if (!offers(picked)) {
            for (String other : Words.LEVELS) {
                if (offers(other)) {
                    return other;
                }
            }
        }
        return picked;
    }

    boolean askedForNotifications() {
        return store.getBoolean("askedNotify", false);
    }

    void setAskedForNotifications() {
        store.edit().putBoolean("askedNotify", true).apply();
    }

    boolean isSaved(String jobId) {
        return store.getStringSet("saved", new HashSet<String>()).contains(jobId);
    }

    /** Remembers that a job's photo is in the gallery. */
    void addSaved(String jobId, String uri, String level, long created) {
        // The set that getStringSet returns must not be changed, so work on a copy.
        Set<String> ids = new HashSet<String>(store.getStringSet("saved", new HashSet<String>()));
        ids.add(jobId);
        JSONArray next = new JSONArray();
        try {
            JSONObject entry = new JSONObject();
            entry.put("uri", uri);
            entry.put("level", level);
            entry.put("created", created);
            next.put(entry);
            JSONArray old = new JSONArray(store.getString("history", "[]"));
            for (int i = 0; i < old.length() && next.length() < HISTORY_SIZE; i++) {
                next.put(old.getJSONObject(i));
            }
        } catch (JSONException ignored) {
            // A broken history only loses old lines on the screen.
        }
        store.edit().putStringSet("saved", ids).putString("history", next.toString()).commit();
    }

    /** Photos already saved, newest first. */
    List<JSONObject> history() {
        List<JSONObject> list = new ArrayList<JSONObject>();
        try {
            JSONArray array = new JSONArray(store.getString("history", "[]"));
            for (int i = 0; i < array.length(); i++) {
                list.add(array.getJSONObject(i));
            }
        } catch (JSONException ignored) {
            // Show what could be read.
        }
        return list;
    }
}
