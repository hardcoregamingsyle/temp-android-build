package local.cloak;

import android.Manifest;
import android.app.job.JobInfo;
import android.app.job.JobParameters;
import android.app.job.JobScheduler;
import android.app.job.JobService;
import android.content.ComponentName;
import android.content.ContentUris;
import android.content.Context;
import android.content.pm.PackageManager;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.provider.MediaStore;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Protects new camera photos by themselves. The phone wakes this up when something new is in the
 * gallery; nothing runs in between.
 */
public final class NewPhotos extends JobService {
    private static final int JOB = 2;
    private static final Uri GALLERY = MediaStore.Images.Media.EXTERNAL_CONTENT_URI;
    private static final Object LOCK = new Object(); // one round at a time
    private static final int MOST_TRIES = 3;
    private static final long LATER = 20 * 60 * 1000L; // what was left over is tried again then

    private static volatile boolean working;

    private volatile boolean stop;

    /** What the phone's owner has to allow for this. */
    static String permission() {
        return Build.VERSION.SDK_INT >= 33 ? Manifest.permission.READ_MEDIA_IMAGES
                : Manifest.permission.READ_EXTERNAL_STORAGE;
    }

    static boolean allowed(Context context) {
        return context.checkSelfPermission(permission()) == PackageManager.PERMISSION_GRANTED;
    }

    static boolean on(Context context) {
        return new Prefs(context).since() > 0 && allowed(context);
    }

    static void turnOn(Context context) {
        Prefs prefs = new Prefs(context);
        prefs.setSeen(Collections.<Long>emptySet());
        prefs.setSince(System.currentTimeMillis() / 1000);
        schedule(context, watching(context));
    }

    static void turnOff(Context context) {
        new Prefs(context).setSince(0);
        context.getSystemService(JobScheduler.class).cancel(JOB);
    }

    /** The app was opened or updated, or the phone restarted: look for new photos, then watch on. */
    static void resume(Context context) {
        if (on(context) && !working) {
            schedule(context, job(context).setMinimumLatency(0));
        }
    }

    private static JobInfo.Builder job(Context context) {
        return new JobInfo.Builder(JOB, new ComponentName(context, NewPhotos.class));
    }

    private static JobInfo.Builder watching(Context context) {
        return job(context)
                .addTriggerContentUri(new JobInfo.TriggerContentUri(GALLERY,
                        JobInfo.TriggerContentUri.FLAG_NOTIFY_FOR_DESCENDANTS))
                .setTriggerContentUpdateDelay(1000)
                .setTriggerContentMaxDelay(5000);
    }

    private static void schedule(Context context, JobInfo.Builder job) {
        try {
            context.getSystemService(JobScheduler.class).schedule(job.build());
        } catch (RuntimeException ignored) {
            // The next time the app is opened it is tried again.
        }
    }

    @Override
    public boolean onStartJob(final JobParameters params) {
        final Context app = getApplicationContext();
        if (!on(app)) {
            return false;
        }
        stop = false;
        new Thread(new Runnable() {
            @Override
            public void run() {
                boolean left = true;
                try {
                    left = round(app);
                } finally {
                    // Watching on takes the place of saying "finished": this way no photo
                    // taken meanwhile is missed. What is left over does not wait for the next one.
                    if (on(app)) {
                        schedule(app, left ? watching(app).setOverrideDeadline(LATER)
                                : watching(app));
                    } else {
                        jobFinished(params, false);
                    }
                }
            }
        }).start();
        return true;
    }

    @Override
    public boolean onStopJob(JobParameters params) {
        stop = true; // after the photo it is working on
        return false;
    }

    /** Protects what is new and says how it went. Returns whether something is left to be done. */
    private boolean round(Context app) {
        synchronized (LOCK) {
            working = true;
            Prefs prefs = new Prefs(app);
            int done = 0;
            int failed = 0;
            String problem = "";
            boolean left = false;
            try {
                List<Long> there = taken(app, prefs.since());
                if (there == null) {
                    return true;
                }
                Set<Long> seen = prefs.seen();
                if (seen.retainAll(new HashSet<Long>(there))) {
                    prefs.setSeen(seen); // no longer in the gallery: no longer worth remembering
                }
                for (long id : there) {
                    if (seen.contains(id)) {
                        continue;
                    }
                    if (stop || prefs.since() == 0) {
                        left = true;
                        break;
                    }
                    Uri photo = ContentUris.withAppendedId(GALLERY, id);
                    // Counted before the work: a photo that makes the app stop is not begun for ever.
                    int tries = prefs.addTry(id);
                    String words = "Something went wrong with a photo.";
                    boolean fine = false;
                    if (tries <= MOST_TRIES) {
                        try {
                            Uri copy = Photos.protect(app, photo, prefs.loudness());
                            prefs.addMade(new Prefs.Made(copy.toString(),
                                    System.currentTimeMillis() / 1000));
                            fine = true;
                            done++;
                        } catch (Exception e) {
                            words = PlainException.words(e);
                        }
                    }
                    if (!fine && exists(app, photo)) {
                        if (tries < MOST_TRIES) {
                            left = true; // it may work later
                            continue;
                        }
                        failed++;
                        problem = words;
                    }
                    seen.add(id);
                    prefs.setSeen(seen);
                    prefs.forgetTries(id);
                }
                return left;
            } finally {
                Painter.rest();
                working = false;
                if (done + failed > 0) {
                    Notices.ready(app, done, failed, problem);
                    WorkService.changed();
                }
            }
        }
    }

    private static boolean exists(Context app, Uri photo) {
        try {
            Cursor row = app.getContentResolver().query(photo,
                    new String[] {MediaStore.MediaColumns._ID}, null, null, null);
            if (row == null) {
                return true;
            }
            try {
                return row.moveToFirst();
            } finally {
                row.close();
            }
        } catch (RuntimeException e) {
            return true;
        }
    }

    /** The camera photos taken since this was turned on, oldest first; null if they cannot be asked for. */
    private static List<Long> taken(Context app, long since) {
        String where = MediaStore.MediaColumns.DATE_ADDED + ">=? AND ("
                + MediaStore.MediaColumns.DATE_TAKEN + " IS NULL OR "
                + MediaStore.MediaColumns.DATE_TAKEN + ">=?) AND "
                + MediaStore.MediaColumns.RELATIVE_PATH + " LIKE 'DCIM/%' AND "
                + MediaStore.MediaColumns.RELATIVE_PATH + " NOT LIKE '%creenshot%'";
        Cursor rows;
        try {
            rows = app.getContentResolver().query(GALLERY,
                    new String[] {MediaStore.MediaColumns._ID}, where,
                    new String[] {Long.toString(since),
                            Long.toString((since - 86400) * 1000)}, // cameras' clocks differ
                    MediaStore.MediaColumns._ID);
        } catch (RuntimeException e) {
            return null;
        }
        if (rows == null) {
            return null;
        }
        List<Long> ids = new ArrayList<Long>();
        try {
            while (rows.moveToNext()) {
                ids.add(rows.getLong(0));
            }
        } finally {
            rows.close();
        }
        return ids;
    }
}
