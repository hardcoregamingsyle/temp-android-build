package local.cloak;

import android.app.Service;
import android.content.ClipData;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.net.Uri;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;
import android.os.SystemClock;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Protects the picked photos, one after the other. It shows a message while it works, so the
 * phone lets it finish when the app is left.
 */
public final class WorkService extends Service {
    static final String STOP = "local.cloak.STOP";
    private static final Handler MAIN = new Handler(Looper.getMainLooper());
    private static final ExecutorService HAND = Executors.newSingleThreadExecutor();
    private static final long AWAKE = 30 * 60 * 1000L; // begins anew with every look

    // The photos picked together, on their way or done last. Main thread only.
    private static int all;
    private static int over;
    private static int failed;
    private static float part; // how much of the photo in hand is done
    private static float begunAt; // how many photos were done when the clock was started
    private static long clock; // 0 = not running: getting ready takes no share of a photo
    private static String problem = ""; // why the last photo that failed did
    private static int undone; // left undone by a Stop, counted when all have had their turn
    private static boolean told; // the message at the end was shown already
    private static boolean inFront; // the screen is before the person, with nothing over it
    private static boolean unseen; // photos failed while it was not, and it has not been since
    private static int carried; // of `failed`: from the photos before, so in a message already
    private static PowerManager.WakeLock awake; // else the phone dozes off in the middle of a photo
    private static final List<Uri> made = new ArrayList<Uri>();
    private static volatile Runnable listener;

    // Photos come in batches; all up to this one are to be left undone, because somebody said stop.
    private static volatile int stopped;
    private static int batch;

    private int latest;
    private volatile Painter.Progress painting; // of the photo in hand

    static void setListener(Runnable next) {
        listener = next;
    }

    /** The screen came before the person, or something came over it. Main thread. */
    static void inFront(boolean now) {
        inFront = now;
        if (now && !busy()) {
            unseen = false; // seen now
        }
    }

    /** Is the app on the screen? (Then the phone gives it its quick cores.) */
    static boolean onScreen() {
        return listener != null;
    }

    static boolean busy() {
        return over < all;
    }

    static int all() {
        return all;
    }

    static int over() {
        return over;
    }

    /** How much is done of everything, of 1000. */
    static int steps() {
        return all == 0 ? 0 : Math.round(1000 * Math.min(1, (over + part) / all));
    }

    /** About how long it still takes, in words; nothing while that cannot be told yet. */
    static String left() {
        float done = over + part - begunAt;
        long time = clock == 0 ? 0 : SystemClock.elapsedRealtime() - clock;
        if (stopping() || time < 4000 || done <= 0) {
            return "";
        }
        return Words.left(Math.round(time / 1000.0 * (all - over - part) / done));
    }

    /** What went wrong, or nothing. */
    static String problem() {
        return failed == 0 ? why() : Words.notDone(failed) + ". " + why();
    }

    /** Why photos failed, and how many a Stop left undone. */
    private static String why() {
        if (undone <= 0) {
            return problem;
        }
        String stop = "Stopped. " + Words.photos(undone) + " not protected.";
        return failed == 0 ? stop : problem + " " + stop;
    }

    /** The copies made so far of the photos picked last. */
    static List<Uri> made() {
        return new ArrayList<Uri>(made);
    }

    /** Tells the screen, if it is there, that something is new. Any thread. */
    static void changed() {
        MAIN.post(new Runnable() {
            @Override
            public void run() {
                if (listener != null) {
                    listener.run();
                }
            }
        });
    }

    /** Leaves the rest undone. Main thread. */
    static void stop() {
        if (busy()) {
            stopped = batch;
            changed();
        }
    }

    static boolean stopping() {
        return busy() && stopped == batch;
    }

    /** Main thread, while the app is on the screen. */
    static void start(Context context, List<Uri> photos, Strength strength) {
        if (photos.isEmpty()) {
            return;
        }
        if (!busy()) {
            // A failure nobody has seen yet is not wiped: these are then counted on with the last ones.
            if (!unseen) {
                all = 0;
                over = 0;
                failed = 0;
                undone = 0;
                problem = "";
                made.clear();
            }
            unseen = false;
            carried = failed;
            part = 0;
            clock = 0;
            told = false;
            tellLost(context);
        }
        Intent intent = new Intent(context, WorkService.class);
        intent.putExtra("strength", strength.name());
        intent.putExtra("batch", batch + 1);
        ClipData clip = ClipData.newRawUri("photos", photos.get(0));
        for (int i = 1; i < photos.size(); i++) {
            clip.addItem(new ClipData.Item(photos.get(i)));
        }
        intent.setClipData(clip);
        // Hands the right to read them on, so it lasts until the work is done.
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        try {
            try {
                context.startForegroundService(intent);
            } catch (SecurityException e) {
                // One of them may not be handed on. The right the screen was given has to do.
                intent.setFlags(0);
                context.startForegroundService(intent);
            }
            all += photos.size();
            batch++;
            Prefs prefs = new Prefs(context);
            prefs.setOwed(prefs.owed() + photos.size());
        } catch (RuntimeException e) {
            problem = "The phone did not let the work start. Open Cloak and try again.";
        }
        changed();
    }

    /** Photos picked before that the phone ended the app over, before they were done: said once. Main thread. */
    static void tellLost(Context context) {
        Prefs prefs = new Prefs(context);
        int lost = prefs.owed();
        if (busy() || lost <= 0) {
            return;
        }
        prefs.setOwed(0);
        problem = "The phone closed Cloak before " + Words.photos(lost) + (lost == 1 ? " was" : " were")
                + " protected. Pick " + (lost == 1 ? "it" : "them") + " again.";
        changed();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        latest = startId; // the newest start may end it, also the one of the Stop button
        if (intent != null && STOP.equals(intent.getAction())) { // the button in the message
            stop();
            if (!busy()) {
                stopSelf(startId);
            }
            return START_NOT_STICKY;
        }
        startForeground(Notices.WORKING,
                Notices.working(this, over, Math.max(1, all), steps(), left()),
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
        ClipData clip = intent == null ? null : intent.getClipData();
        if (clip == null) {
            stopSelf(startId);
            return START_NOT_STICKY;
        }
        final Context app = getApplicationContext();
        stayAwake(app);
        final Strength strength = Strength.of(intent.getStringExtra("strength"));
        final int mine = intent.getIntExtra("batch", 0);
        for (int i = 0; i < clip.getItemCount(); i++) {
            final Uri photo = clip.getItemAt(i).getUri();
            HAND.execute(new Runnable() {
                @Override
                public void run() {
                    one(app, photo, strength, mine);
                }
            });
        }
        return START_NOT_STICKY;
    }

    private void one(Context app, Uri photo, Strength strength, final int batchOf) {
        Uri copy = null;
        String words = null;
        try {
            if (batchOf > stopped) {
                Painter.Progress progress = new Painter.Progress() {
                    @Override
                    public boolean stop(int done, int looks) {
                        if (looks > 0) {
                            tell((float) done / looks);
                        }
                        return batchOf <= stopped;
                    }
                };
                painting = progress;
                copy = Photos.protect(app, photo, strength, progress);
                new Prefs(app).addMade(new Prefs.Made(copy.toString(),
                        System.currentTimeMillis() / 1000));
            }
        } catch (Painter.Stopped e) {
            // As asked.
        } catch (Exception e) {
            words = PlainException.words(e);
        }
        final Uri result = copy;
        final String trouble = words;
        MAIN.post(new Runnable() {
            @Override
            public void run() {
                finished(result, trouble);
            }
        });
    }

    /** So much of the photo in hand is done. Any thread. */
    private void tell(final float share) {
        MAIN.post(new Runnable() {
            @Override
            public void run() {
                stayAwake(WorkService.this);
                part = share;
                if (clock == 0) { // from the first look on
                    clock = SystemClock.elapsedRealtime();
                    begunAt = over + part;
                }
                Notices.show(WorkService.this, Notices.WORKING,
                        Notices.working(WorkService.this, over, all, steps(), left()));
                changed();
            }
        });
    }

    /** Main thread. */
    private static void stayAwake(Context context) {
        if (awake == null) {
            awake = context.getSystemService(PowerManager.class)
                    .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "cloak:photos");
            awake.setReferenceCounted(false);
        }
        awake.acquire(AWAKE);
    }

    private void finished(Uri copy, String trouble) {
        Prefs prefs = new Prefs(this);
        prefs.setOwed(Math.max(0, prefs.owed() - 1));
        over++;
        part = 0;
        if (copy != null) {
            made.add(copy);
        } else if (clock != 0) {
            begunAt++; // skipped or failed: not counted as time spent, or the time left comes out too low
        }
        if (trouble != null) {
            failed++;
            problem = trouble;
        }
        if (busy()) {
            Notices.show(this, Notices.WORKING,
                    Notices.working(this, over, all, steps(), left()));
        } else {
            // What was neither made nor failed was left undone by a Stop: said too, beside any failures.
            undone = all - made.size() - failed;
            HAND.execute(new Runnable() {
                @Override
                public void run() {
                    Painter.rest();
                }
            });
            stopForeground(STOP_FOREGROUND_REMOVE);
            Notices.clear(this, Notices.WORKING);
            stopSelf(latest);
            unseen = !inFront && failed > carried; // (the carried ones were on the screen since)
            if (!inFront && !told) { // left, or under the photo picker: said in a message as well
                Notices.ready(this, made.size(), failed - carried, why());
            }
            if (awake != null) {
                awake.release();
            }
        }
        changed();
    }

    /** Newer phones allow a few hours of this a day. What is left is told here: the app may be gone soon. */
    @Override
    public void onTimeout(int startId, int type) {
        if (busy()) {
            stopped = batch;
            failed = all - made.size();
            undone = 0; // counted with the failed
            problem = "The phone stopped this work after a few hours. Open Cloak and pick the rest again.";
            Painter.Progress now = painting;
            if (now != null) {
                Painter.letGo(this, now); // ending the app now would not be about memory
            }
            told = true;
            Prefs prefs = new Prefs(this);
            prefs.setOwed(0); // they are told here
            prefs.setStoppedShort(failed); // and on the screen, should the app be gone by then
            Notices.ready(this, made.size(), failed - carried, problem);
            changed();
        }
        stopSelf();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
