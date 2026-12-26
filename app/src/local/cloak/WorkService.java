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

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Protects the picked photos, one after the other. It shows a message while it works, so the
 * phone lets it finish when the app is left.
 */
public final class WorkService extends Service {
    private static final Handler MAIN = new Handler(Looper.getMainLooper());
    private static final ExecutorService HAND = Executors.newSingleThreadExecutor();

    // The photos picked together, on their way or done last. Main thread only.
    private static int all;
    private static int over;
    private static int failed;
    private static String problem = "";
    private static final List<Uri> made = new ArrayList<Uri>();
    private static Runnable listener;

    private int latest;

    static void setListener(Runnable next) {
        listener = next;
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

    /** What went wrong, or nothing. */
    static String problem() {
        return failed == 0 ? problem : Words.notDone(failed) + ". " + problem;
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

    /** Main thread, while the app is on the screen. */
    static void start(Context context, List<Uri> photos, float strength) {
        if (photos.isEmpty()) {
            return;
        }
        if (!busy()) {
            all = 0;
            over = 0;
            failed = 0;
            problem = "";
            made.clear();
        }
        Intent intent = new Intent(context, WorkService.class);
        intent.putExtra("strength", strength);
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
        } catch (RuntimeException e) {
            problem = "The phone did not let the work start. Open Cloak and try again.";
        }
        changed();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        latest = startId;
        startForeground(Notices.WORKING, Notices.working(this, over, Math.max(1, all)),
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
        ClipData clip = intent == null ? null : intent.getClipData();
        if (clip == null) {
            stopSelf(startId);
            return START_NOT_STICKY;
        }
        final Context app = getApplicationContext();
        final float strength = intent.getFloatExtra("strength", 1.0f);
        for (int i = 0; i < clip.getItemCount(); i++) {
            final Uri photo = clip.getItemAt(i).getUri();
            HAND.execute(new Runnable() {
                @Override
                public void run() {
                    one(app, photo, strength);
                }
            });
        }
        return START_NOT_STICKY;
    }

    private void one(Context app, Uri photo, float strength) {
        Uri copy = null;
        String words = null;
        try {
            copy = Photos.protect(app, photo, strength);
            new Prefs(app).addMade(new Prefs.Made(copy.toString(),
                    System.currentTimeMillis() / 1000));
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

    private void finished(Uri copy, String trouble) {
        over++;
        if (copy != null) {
            made.add(copy);
        }
        if (trouble != null) {
            failed++;
            problem = trouble;
        }
        if (busy()) {
            Notices.show(this, Notices.WORKING, Notices.working(this, over, all));
        } else {
            HAND.execute(new Runnable() {
                @Override
                public void run() {
                    Painter.rest();
                }
            });
            stopForeground(STOP_FOREGROUND_REMOVE);
            Notices.clear(this, Notices.WORKING);
            stopSelf(latest);
            if (listener == null) {
                Notices.ready(this, made.size(), failed, problem);
            }
        }
        changed();
    }

    /** Newer phones allow a few hours of this a day. */
    @Override
    public void onTimeout(int startId, int type) {
        stopSelf();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
