package local.cloak;

import android.Manifest;
import android.app.job.JobInfo;
import android.app.job.JobParameters;
import android.app.job.JobScheduler;
import android.app.job.JobService;
import android.content.ComponentName;
import android.content.ContentResolver;
import android.content.ContentUris;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.PackageManager;
import android.database.Cursor;
import android.net.Uri;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Bundle;
import android.os.SystemClock;
import android.provider.MediaStore;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Protects new camera photos by themselves, while the phone charges: it is hard work, and the
 * battery should not pay for it. The phone wakes this up when something new is in the gallery and
 * the charger is in; nothing runs in between.
 */
public final class NewPhotos extends JobService {
    private static final int JOB = 2;
    private static final Uri GALLERY = MediaStore.Images.Media.EXTERNAL_CONTENT_URI;
    private static final Object LOCK = new Object(); // one round at a time
    private static final int MOST_TRIES = 3;
    private static final int MOST_TROUBLES = 12; // hours of trying, when it is the phone that cannot
    private static final long LATER = 20 * 60 * 1000L; // what did not work is tried again then
    private static final long SOON = 5 * 1000L; // the phone stops such work after ten minutes: go on
    private static final long WHOLE_TURN = 9 * 60 * 1000L; // who had that long and was not done, is slow
    // On many phones work like this gets only the slow cores: a photo gets the looks that fit in this.
    private static final long ROOM_FOR_LOOKS = 8 * 60 * 1000L;

    // How a round ended.
    private static final int ALL_DONE = 0;
    private static final int SOME_LEFT = 1;
    private static final int NO_ROOM = 2;
    private static final int CUT_SHORT = 3;

    private static volatile boolean working;

    private volatile boolean stop;
    private volatile Painter.Progress mine; // of the round that is going on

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
        prefs.setCameraProblem("");
        prefs.setSeen(Collections.<Long>emptySet());
        prefs.setSince(System.currentTimeMillis() / 1000);
        schedule(context, watching(context));
    }

    static void turnOff(Context context) {
        new Prefs(context).setSince(0);
        new Prefs(context).setCameraProblem("");
        context.getSystemService(JobScheduler.class).cancel(JOB);
        Notices.clear(context, Notices.WAITING); // nothing is tried again any more
    }

    /** The app was opened or updated, or the phone restarted: look for new photos, then watch on. */
    static void resume(Context context) {
        if (on(context) && !working) {
            schedule(context, job(context).setMinimumLatency(0));
        }
    }

    private static JobInfo.Builder job(Context context) {
        return new JobInfo.Builder(JOB, new ComponentName(context, NewPhotos.class))
                .setRequiresCharging(true);
    }

    private static JobInfo.Builder watching(Context context) {
        return job(context)
                .addTriggerContentUri(new JobInfo.TriggerContentUri(GALLERY,
                        JobInfo.TriggerContentUri.FLAG_NOTIFY_FOR_DESCENDANTS))
                .setTriggerContentUpdateDelay(1000)
                .setTriggerContentMaxDelay(5000);
    }

    private static boolean plugged(Context context) {
        Intent battery = context.registerReceiver(null,
                new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        return battery != null && battery.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0;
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
        if (!plugged(app)) {
            // The time was up for what was left over. It waits for the charger now.
            schedule(app, job(app).setMinimumLatency(SOON));
            return false;
        }
        stop = false;
        new Thread(new Runnable() {
            @Override
            public void run() {
                int end = SOME_LEFT;
                try {
                    end = round(app);
                } finally {
                    // Watching on takes the place of saying "finished": this way no photo
                    // taken meanwhile is missed. What is left over does not wait for the next one.
                    // Without room nothing is watched: every vain try to save would wake it again.
                    if (on(app)) {
                        schedule(app, end == CUT_SHORT ? job(app).setMinimumLatency(SOON)
                                : end == NO_ROOM ? job(app).setMinimumLatency(LATER)
                                : end == SOME_LEFT ? watching(app).setOverrideDeadline(LATER)
                                : watching(app));
                    } else {
                        jobFinished(params, false);
                    }
                    Painter.rest(); // last: giving back takes a while, and new photos are watched for already
                }
            }
        }).start();
        return true;
    }

    @Override
    public boolean onStopJob(JobParameters params) {
        stop = true; // at the next look; the photo it is working on is begun anew later
        Painter.Progress now = mine;
        if (now != null) {
            Painter.letGo(this, now);
        }
        return true; // go on later, should the app be gone before it can say so itself
    }

    /** Protects what is new, also what comes while it works, and says how it went. */
    private int round(final Context app) {
        synchronized (LOCK) {
            working = true;
            final Prefs prefs = new Prefs(app);
            final long[] begunAt = {0}; // when the work on the photo in hand began, not the waiting for it
            final long[] timed = {0, 0}; // the first look timed: when, and how many were done then
            final String[] less = {""}; // what the photo in hand got less of
            Painter.Progress progress = new Painter.Progress() {
                @Override
                public int looks(int asked, int normal) {
                    timed[0] = 0;
                    long pace = prefs.pace(); // milliseconds a look takes here; 0 = not known yet
                    // (never under half of the usual: less would hardly protect)
                    int room = pace > 0 ? (int) Math.max(normal / 2, ROOM_FOR_LOOKS / pace) : asked;
                    int got = Math.min(asked, room);
                    less[0] = got < normal ? "protected less (slow phone)"
                            : got < asked ? "less than Strong (slow phone)" : "";
                    return got;
                }

                @Override
                public boolean stop(int over, int looks) {
                    long now = SystemClock.uptimeMillis(); // (a sleeping phone is not a slow one)
                    boolean enough = stop || prefs.since() == 0 || !plugged(app);
                    if (looks == 0) { // another photo is in hand still
                        begunAt[0] = now;
                    } else if (enough || WorkService.onScreen() || WorkService.busy()) {
                        timed[0] = 0; // then it is not as quick as in the background: nothing to learn
                    } else if (timed[0] == 0) {
                        timed[0] = now;
                        timed[1] = over;
                    } else if (over - timed[1] >= 4) {
                        prefs.setPace((now - timed[0]) / (over - timed[1]));
                    }
                    return enough;
                }
            };
            mine = progress;
            int done = 0;
            int failed = 0;
            boolean left = false;
            Set<Long> begun = new HashSet<Long>(); // in this round: what fails waits for the next
            try {
                while (true) {
                    List<Long> there = taken(app, prefs.since(), false);
                    if (there == null) {
                        return SOME_LEFT;
                    }
                    Set<Long> seen = prefs.seen();
                    forgetOld(app, prefs, seen, there);
                    boolean fresh = false;
                    for (long id : there) {
                        if (seen.contains(id) || !begun.add(id)) {
                            continue;
                        }
                        if (stop || prefs.since() == 0) {
                            return CUT_SHORT;
                        }
                        fresh = true;
                        Uri photo = ContentUris.withAppendedId(GALLERY, id);
                        // Counted before the work: a photo that makes the app stop is not begun for ever.
                        int tries = prefs.addTry(id);
                        String words = "It took too long, or something went wrong. "
                                + "Open Cloak and pick the photo there.";
                        begunAt[0] = SystemClock.uptimeMillis();
                        less[0] = "";
                        boolean fine = false;
                        if (tries <= MOST_TRIES) {
                            Strength strength = prefs.strength();
                            boolean lowered = tries > 1 && strength == Strength.STRONG;
                            if (lowered) {
                                strength = Strength.NORMAL; // four times the work may never fit into a turn
                            }
                            try {
                                Uri copy = Photos.protect(app, photo, strength, progress);
                                prefs.addMade(new Prefs.Made(copy.toString(),
                                        System.currentTimeMillis() / 1000,
                                        less[0].length() > 0 || !lowered ? less[0] : "Normal, not Strong"));
                                prefs.clearTroubles();
                                Notices.clear(app, Notices.WAITING); // and so does a message saying they wait
                                if (prefs.cameraProblem().length() > 0) {
                                    tellScreen(prefs, ""); // it goes again: the screen says so at once
                                }
                                fine = true;
                                done++;
                            } catch (Painter.Stopped e) {
                                // Not the photo's fault, unless it had all the time there is.
                                if (SystemClock.uptimeMillis() - begunAt[0] < WHOLE_TURN) {
                                    prefs.forgetTries(id);
                                }
                                return CUT_SHORT;
                            } catch (Exception e) {
                                words = PlainException.words(e);
                                PlainException why = e instanceof PlainException ? (PlainException) e : null;
                                if (why != null && why.full) {
                                    prefs.forgetTries(id); // not this photo's fault
                                    tellScreen(prefs, words);
                                    Notices.waiting(app, words);
                                    return NO_ROOM;
                                }
                                if (why != null && why.later) { // the phone, not the photo: wait
                                    if (prefs.addTrouble(id) < MOST_TROUBLES) {
                                        prefs.forgetTries(id);
                                        tellScreen(prefs, words);
                                        Notices.waiting(app, words);
                                        return NO_ROOM;
                                    }
                                    prefs.clearTroubles();
                                    prefs.setCameraProblem(""); // it is given up: nothing waits for it
                                    tries = MOST_TRIES; // for hours now: say so, and go on to the others
                                }
                            }
                        }
                        if (!fine && exists(app, photo)) {
                            if (tries < MOST_TRIES) {
                                left = true; // it may work later
                                continue;
                            }
                            failed++;
                            prefs.addMissed();
                            WorkService.changed(); // on the screen at once: the round may be long
                            Notices.ready(app, 0, 1, words); // at once: the phone may end the app any moment
                        }
                        seen.add(id);
                        prefs.setSeen(seen);
                        prefs.forgetTries(id);
                    }
                    if (!fresh) { // nothing came while it worked
                        Notices.clear(app, Notices.WAITING);
                        if (prefs.cameraProblem().length() > 0) {
                            tellScreen(prefs, ""); // nothing waits any more
                        }
                        return left ? SOME_LEFT : ALL_DONE;
                    }
                }
            } finally {
                working = false;
                if (done > 0) {
                    Notices.ready(app, done, 0, "");
                }
                if (done + failed > 0) {
                    WorkService.changed();
                }
            }
        }
    }

    private static void tellScreen(Prefs prefs, String words) {
        prefs.setCameraProblem(words);
        WorkService.changed();
    }

    /** Photos that are no longer in the gallery, nor in its bin, are not worth remembering. */
    private static void forgetOld(Context app, Prefs prefs, Set<Long> seen, List<Long> there) {
        if (new HashSet<Long>(there).containsAll(seen)) {
            return;
        }
        List<Long> withBin = taken(app, prefs.since(), true);
        if (withBin != null && seen.retainAll(new HashSet<Long>(withBin))) {
            prefs.setSeen(seen);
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

    /** Still there, and not lying in the gallery's bin (Android 11 on has one). */
    static boolean inGallery(Context app, Uri photo) {
        if (Build.VERSION.SDK_INT < 30) {
            return exists(app, photo);
        }
        try {
            Cursor row = app.getContentResolver().query(photo,
                    new String[] {MediaStore.MediaColumns.IS_TRASHED}, null, null, null);
            if (row == null) {
                return true;
            }
            try {
                return row.moveToFirst() && row.getInt(0) == 0;
            } finally {
                row.close();
            }
        } catch (RuntimeException e) {
            return true;
        }
    }

    /**
     * The camera photos taken since this was turned on, oldest first; null if they cannot be
     * asked for. `withBin`: also those thrown away, which may still be brought back.
     */
    private static List<Long> taken(Context app, long since, boolean withBin) {
        String where = MediaStore.MediaColumns.DATE_ADDED + ">=? AND ("
                + MediaStore.MediaColumns.DATE_TAKEN + " IS NULL OR "
                + MediaStore.MediaColumns.DATE_TAKEN + ">=?) AND "
                + MediaStore.MediaColumns.RELATIVE_PATH + " LIKE 'DCIM/%' AND "
                + MediaStore.MediaColumns.RELATIVE_PATH + " NOT LIKE '%creenshot%'";
        Bundle question = new Bundle();
        question.putString(ContentResolver.QUERY_ARG_SQL_SELECTION, where);
        question.putStringArray(ContentResolver.QUERY_ARG_SQL_SELECTION_ARGS,
                new String[] {Long.toString(since),
                        Long.toString((since - 86400) * 1000)}); // cameras' clocks differ
        question.putString(ContentResolver.QUERY_ARG_SQL_SORT_ORDER, MediaStore.MediaColumns._ID);
        if (withBin && Build.VERSION.SDK_INT >= 30) {
            question.putInt(MediaStore.QUERY_ARG_MATCH_TRASHED, MediaStore.MATCH_INCLUDE);
            question.putInt(MediaStore.QUERY_ARG_MATCH_PENDING, MediaStore.MATCH_INCLUDE);
        }
        Cursor rows;
        try {
            rows = app.getContentResolver().query(GALLERY,
                    new String[] {MediaStore.MediaColumns._ID}, question, null);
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
