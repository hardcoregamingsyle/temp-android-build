package local.cloak;

import org.json.JSONException;
import org.json.JSONObject;

/** One photo on the laptop. */
final class Job {
    String id;
    String state;
    String level;
    int position;
    double progress;
    double etaSeconds; // below zero means not known
    String message;
    long created;

    static Job from(JSONObject o) throws JSONException {
        Job job = new Job();
        job.id = o.getString("id");
        if (!job.id.matches("[0-9a-fA-F]{16}")) {
            throw new JSONException("bad id");
        }
        job.state = o.getString("state");
        job.level = o.optString("level", "balanced");
        job.position = o.optInt("position", 0);
        job.progress = o.optDouble("progress", 0);
        job.etaSeconds = o.isNull("eta_seconds") ? -1 : o.optDouble("eta_seconds", -1);
        job.message = o.isNull("message") ? "" : o.optString("message", "");
        job.created = o.optLong("created", 0);
        return job;
    }
}
