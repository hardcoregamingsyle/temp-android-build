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
import java.util.List;

/**
 * Protects new camera photos by themselves. The phone wakes this up when something new is in the
 * gallery; nothing runs in between.
 */
public final class NewPhotos extends JobService {
    private static final int JOB = 2;
    private static final Uri GALLERY = MediaStore.Images.Media.EXTERNAL_CONTENT_URI;
    private static final Object LOCK = new Object(); // one round at a time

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
        new Prefs(context).setSince(System.currentTimeMillis() / 1000);
        schedule(context, watching(context));
    }

    static void turnOff(Context context) {
        new Prefs(context).setSince(0);
        context.getSystemService(JobScheduler.class).cancel(JOB);
    }

    /** After a restart of the phone or an update: look for photos taken meanwhile, then watch on. */
    static void resume(Context context) {
        if (on(context)
                && context.getSystemService(JobScheduler.class).getPendingJob(JOB) == null) {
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
                int count = 0;
                try {
                    count = round(app);
                } finally {
                    if (count > 0) {
                        Notices.ready(app, count);
                        WorkService.changed();
                    }
                    // Watching on takes the place of saying "finished": this way no photo
                    // taken meanwhile is missed.
                    if (on(app)) {
                        schedule(app, watching(app));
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

    /** Returns how many photos were protected. */
    private int round(Context app) {
        synchronized (LOCK) {
            Prefs prefs = new Prefs(app);
            int count = 0;
            for (long id : fresh(app, prefs)) {
                if (stop || prefs.since() == 0) {
                    break;
                }
                // A photo that made the app stop twice is left alone.
                if (prefs.tries(id) < 2) {
                    prefs.addTry(id);
                    try {
                        Uri copy = Photos.protect(app, ContentUris.withAppendedId(GALLERY, id),
                                prefs.loudness());
                        prefs.addMade(new Prefs.Made(copy.toString(),
                                System.currentTimeMillis() / 1000));
                        count++;
                    } catch (Exception ignored) {
                        // No photo after all, or already gone. The photo itself is untouched.
                    }
                }
                prefs.addSeen(id);
            }
            Painter.rest();
            return count;
        }
    }

    /** The camera photos taken since this was turned on and not dealt with yet, oldest first. */
    private static List<Long> fresh(Context app, Prefs prefs) {
        List<Long> ids = new ArrayList<Long>();
        long since = prefs.since();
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
            return ids;
        }
        if (rows == null) {
            return ids;
        }
        try {
            while (rows.moveToNext()) {
                if (!prefs.isSeen(rows.getLong(0))) {
                    ids.add(rows.getLong(0));
                }
            }
        } finally {
            rows.close();
        }
        return ids;
    }
}
