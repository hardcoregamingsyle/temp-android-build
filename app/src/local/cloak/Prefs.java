package local.cloak;

import android.content.Context;
import android.content.SharedPreferences;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Everything the app remembers. */
final class Prefs {
    private static final int HISTORY_SIZE = 20;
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

    Strength strength() {
        return Strength.of(store.getString("strength", ""));
    }

    void setStrength(Strength strength) {
        store.edit().putString("strength", strength.name()).apply();
    }

    // ---- new camera photos ----

    /** Since when (in seconds) new camera photos are protected by themselves; 0 = they are not. */
    long since() {
        return store.getLong("since", 0);
    }

    void setSince(long seconds) {
        store.edit().putLong("since", seconds).commit();
    }

    /** The camera photos that are dealt with: their numbers in the phone's gallery. */
    Set<Long> seen() {
        return new LinkedHashSet<Long>(numbers("seen").keySet());
    }

    void setSeen(Set<Long> ids) {
        StringBuilder text = new StringBuilder();
        for (long id : ids) {
            text.append(id).append(',');
        }
        store.edit().putString("seen", text.toString()).commit();
    }

    /** Counts that work on this photo is begun, and returns how often that is now. */
    int addTry(long id) {
        Map<Long, Integer> tries = numbers("tries");
        int now = (tries.containsKey(id) ? tries.get(id) : 0) + 1;
        tries.put(id, now);
        setTries(tries);
        return now;
    }

    void forgetTries(long id) {
        Map<Long, Integer> tries = numbers("tries");
        if (tries.remove(id) != null) {
            setTries(tries);
        }
    }

    private void setTries(Map<Long, Integer> tries) {
        StringBuilder text = new StringBuilder();
        for (Map.Entry<Long, Integer> one : tries.entrySet()) {
            text.append(one.getKey()).append(':').append(one.getValue()).append(',');
        }
        store.edit().putString("tries", text.toString()).commit();
    }

    /** Reads "12,15," or "12:1,15:3,". */
    private Map<Long, Integer> numbers(String name) {
        Map<Long, Integer> found = new LinkedHashMap<Long, Integer>();
        for (String word : store.getString(name, "").split(",")) {
            try {
                int colon = word.indexOf(':');
                found.put(Long.valueOf(colon < 0 ? word : word.substring(0, colon)),
                        colon < 0 ? 0 : Integer.parseInt(word.substring(colon + 1)));
            } catch (NumberFormatException ignored) {
                // Nothing there.
            }
        }
        return found;
    }

    // ---- photos picked, not done yet ----

    /** So many picked photos are still waiting to be done: should the phone end the app, they are told. */
    int owed() {
        return store.getInt("owed", 0);
    }

    void setOwed(int count) {
        store.edit().putInt("owed", count).commit();
    }

    /** Picked photos the phone stopped the work over, until that was on the screen. */
    int stoppedShort() {
        return store.getInt("stoppedShort", 0);
    }

    void setStoppedShort(int count) {
        store.edit().putInt("stoppedShort", count).commit();
    }

    // ---- times the phone could not do a camera photo ----

    /** One more time it was the phone, not this photo; returns how often in a row that is now. */
    int addTrouble(long id) {
        int now = store.getLong("troubled", -1) == id ? store.getInt("troubles", 0) + 1 : 1;
        store.edit().putLong("troubled", id).putInt("troubles", now).commit();
        return now;
    }

    void clearTroubles() {
        if (store.contains("troubles")) {
            store.edit().remove("troubles").commit();
        }
    }

    // ---- what the phone turned out to be like ----

    /** Milliseconds a look takes while the phone charges, in the background; 0 = not known. */
    long pace() {
        return store.getLong("pace", 0);
    }

    void setPace(long milliseconds) {
        store.edit().putLong("pace", milliseconds).apply();
    }

    /** The process that is at work on a photo now; 0 = none. */
    int paintingPid() {
        return store.getInt("painting", 0);
    }

    void setPaintingPid(int pid) {
        store.edit().putInt("painting", pid).commit();
    }

    /** How often Android ended the app for memory while it was at work, since it last went well with all AIs. */
    int memoryKills() {
        return store.getInt("memoryKills", 0);
    }

    void addMemoryKill() {
        store.edit().putInt("memoryKills", memoryKills() + 1).commit();
    }

    void clearMemoryKills() {
        if (store.contains("memoryKills")) {
            store.edit().remove("memoryKills").commit();
        }
    }

    /** A new version may need less: what was learnt about the phone is learnt again. */
    void forgetPhone() {
        store.edit().remove("pace").remove("memoryKills").remove("painting").commit();
    }

    // ---- camera photos that could not be done: said on the screen as well ----

    String cameraProblem() {
        return store.getString("cameraProblem", "");
    }

    void setCameraProblem(String words) {
        if (!words.equals(cameraProblem())) {
            store.edit().putString("cameraProblem", words).commit();
        }
    }

    int missed() {
        return store.getInt("missed", 0);
    }

    void addMissed() {
        store.edit().putInt("missed", missed() + 1).commit();
    }

    /** So many of them were on the screen. */
    void forgetMissed(int shown) {
        store.edit().putInt("missed", Math.max(0, missed() - shown)).commit();
    }

    // ---- messages ----

    boolean askedForNotifications() {
        return store.getBoolean("askedNotify", false);
    }

    void setAskedForNotifications() {
        store.edit().putBoolean("askedNotify", true).apply();
    }

    boolean toldToKeepRunning() {
        return store.getBoolean("toldKeepRunning", false);
    }

    void setToldToKeepRunning() {
        store.edit().putBoolean("toldKeepRunning", true).apply();
    }

    // ---- what was made ----

    void addMade(Made made) {
        synchronized (LOCK) {
            JSONArray next = new JSONArray();
            try {
                JSONObject entry = new JSONObject();
                entry.put("uri", made.uri);
                entry.put("created", made.created);
                if (made.less.length() > 0) {
                    entry.put("less", made.less);
                }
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
                list.add(new Made(entry.optString("uri", ""), entry.optLong("created", 0),
                        entry.optString("less", "")));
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
        final String less; // "", or what this copy got less of

        Made(String uri, long created) {
            this(uri, created, "");
        }

        Made(String uri, long created, String less) {
            this.uri = uri;
            this.created = created;
            this.less = less;
        }
    }
}
