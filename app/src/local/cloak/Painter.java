package local.cloak;

import android.app.ActivityManager;
import android.app.ApplicationExitInfo;
import android.content.Context;
import android.graphics.Bitmap;
import android.os.Build;
import android.system.OsConstants;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.security.SecureRandom;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.ReentrantLock;

/**
 * The noise itself. A few small AIs that cut people out of photos (assets/looks) look at the photo
 * again and again, and the C code in app/native works out from that what confuses them.
 */
final class Painter {
    /** Told after every look: so many of so many are done. 0 of 0: another photo is in hand still. */
    interface Progress {
        /** true = stop here; the photo stays as it was. */
        boolean stop(int done, int all);

        /** How many looks this photo gets: `asked` by the chosen strength; `normal` are the usual ones. */
        default int looks(int asked, int normal) {
            return asked;
        }
    }

    /** The work was stopped on purpose. */
    static final class Stopped extends IOException {
    }

    private static final int FINE = 0;
    private static final int BAD_PHOTO = 1;
    private static final int NO_MEMORY = 2;
    private static final int STOPPED = 4;
    private static final String FOLDER = "looks/";
    // Phones with less memory than this leave out the AIs the recipe names after "small=".
    private static final long MUCH = 6_000_000_000L; // (one kill on such a phone may have been anything)
    private static final long SMALL = 3300L * 1000 * 1000;

    // One photo at a time, whoever asks, in the order they came. It guards what follows.
    private static final ReentrantLock TURN = new ReentrantLock(true);
    private static volatile Progress inHand; // whose photo is being worked on
    private static boolean spared; // an AI was left out of the ones awake
    private static boolean ready; // the C code is loaded
    private static long spot; // 0 = the AIs are not there yet
    private static String recipe; // how many looks, how large a step, and so on
    private static final SecureRandom CHANCE = new SecureRandom();

    private Painter() {
    }

    /** Adds the noise to the picture where it lies. */
    static void protect(Context context, Bitmap picture, Strength strength, Progress progress)
            throws IOException {
        try {
            while (!TURN.tryLock(500, TimeUnit.MILLISECONDS)) {
                if (progress.stop(0, 0)) {
                    throw new Stopped();
                }
            }
        } catch (InterruptedException e) {
            throw new Stopped();
        }
        try {
            work(context, picture, strength, progress);
        } finally {
            TURN.unlock();
        }
    }

    private static void work(Context context, Bitmap picture, Strength strength,
            Progress progress) throws IOException {
        lookBack(context);
        // Should Android end the app for memory while this goes on, the next time knows.
        Prefs prefs = new Prefs(context);
        inHand = progress;
        prefs.setPaintingPid(android.os.Process.myPid());
        int said;
        try {
            if (spot == 0) {
                wake(context);
            }
            int looks = progress.looks(strength.looks(recipe), Strength.NORMAL.looks(recipe));
            // What the looks see is another secret in every photo. The number is never kept.
            said = paint(spot, picture, recipe + ";looks=" + looks, strength.more,
                    CHANCE.nextLong(), progress);
        } finally {
            prefs.setPaintingPid(0);
            inHand = null;
        }
        if (said == FINE && !spared) {
            prefs.clearMemoryKills(); // with all its AIs it went well: that once was something else
        }
        if (said == STOPPED) {
            throw new Stopped();
        }
        if (said == BAD_PHOTO) {
            throw new PlainException("This photo is too narrow to work on.");
        }
        if (said == NO_MEMORY) {
            throw tooLittleMemory();
        }
        if (said != FINE) {
            throw cannotStart();
        }
    }

    /** Gives the memory back when nothing is left to do. If somebody still works, they do it at their end. */
    static void rest() {
        if (!TURN.tryLock()) {
            return;
        }
        try {
            if (spot != 0) {
                close(spot);
                spot = 0;
            }
        } finally {
            TURN.unlock();
        }
    }

    private static void wake(Context context) throws IOException {
        if (!ready) {
            try {
                System.loadLibrary("spot");
            } catch (UnsatisfiedLinkError e) {
                throw new PlainException("This app does not work on this kind of phone.");
            }
            ready = true;
        }
        long next = open();
        if (next == 0) {
            throw cannotStart();
        }
        int said = FINE;
        boolean fine = false;
        try {
            StringBuilder rest = new StringBuilder();
            String[] names = new String[0];
            List<String> left = Collections.emptyList();
            for (String word : text(context, FOLDER + "recipe.txt").trim().split(";")) {
                if (word.startsWith("ais=")) {
                    names = word.substring(4).split("\\+");
                } else if (word.startsWith("small=")) {
                    left = Arrays.asList(word.substring(6).split("\\+"));
                } else {
                    rest.append(rest.length() == 0 ? "" : ";").append(word);
                }
            }
            boolean little = little(context);
            spared = false;
            fine = names.length > 0;
            for (String name : names) {
                if (little && left.contains(name)) {
                    spared = true;
                } else if (fine) {
                    said = add(next, context.getAssets(), FOLDER + "look_" + name + ".onnx");
                    fine = said == FINE;
                }
            }
            recipe = rest.toString();
        } finally {
            if (!fine) {
                close(next);
            }
        }
        if (!fine) {
            throw said == NO_MEMORY ? tooLittleMemory() : cannotStart();
        }
        spot = next;
    }

    /** Did Android end Cloak for memory while it was at work? Then this phone may be a little one after all. */
    static void lookBack(Context context) {
        Prefs prefs = new Prefs(context);
        int pid = prefs.paintingPid();
        if (pid == 0 || pid == android.os.Process.myPid()) {
            return;
        }
        prefs.setPaintingPid(0);
        if (Build.VERSION.SDK_INT < 30) {
            return; // older phones do not say why an app was ended
        }
        List<ApplicationExitInfo> ends = context.getSystemService(ActivityManager.class)
                .getHistoricalProcessExitReasons(null, pid, 1);
        if (ends.isEmpty()) {
            return;
        }
        int why = ends.get(0).getReason();
        // Where the phone can say "for memory", a plain kill was for something else.
        if (why == ApplicationExitInfo.REASON_LOW_MEMORY
                || why == ApplicationExitInfo.REASON_SIGNALED && ends.get(0).getStatus() == OsConstants.SIGKILL
                && !ActivityManager.isLowMemoryKillReportSupported()) {
            prefs.addMemoryKill();
        }
    }

    /** A phone that cannot give one app much memory, going by its size. */
    static boolean small(Context context) {
        if (!android.os.Process.is64Bit()) {
            return true;
        }
        return memory(context) < SMALL;
    }

    /** Small by its size, or Android ended the app for memory: once, or twice on a phone with much of it. */
    static boolean little(Context context) {
        if (small(context)) {
            return true;
        }
        return new Prefs(context).memoryKills() >= (memory(context) < MUCH ? 1 : 2);
    }

    private static long memory(Context context) {
        ActivityManager.MemoryInfo memory = new ActivityManager.MemoryInfo();
        context.getSystemService(ActivityManager.class).getMemoryInfo(memory);
        return memory.totalMem;
    }

    /** The phone stopped `whose` work: should it end the app now, that says nothing about memory. */
    static void letGo(Context context, Progress whose) {
        if (inHand == whose) {
            new Prefs(context).setPaintingPid(0);
        }
    }

    private static PlainException tooLittleMemory() {
        return PlainException.later("The phone has too little memory free for this. "
                + "Close other apps and try again.");
    }

    private static PlainException cannotStart() {
        return PlainException.later("Cloak could not start its noise maker. Restart the phone. "
                + "If that does not help, install the app again.");
    }

    /** A text among the app's own files. */
    static String text(Context context, String name) throws IOException {
        InputStream in = context.getAssets().open(name);
        try {
            ByteArrayOutputStream all = new ByteArrayOutputStream();
            byte[] part = new byte[4096];
            int n;
            while ((n = in.read(part)) != -1) {
                all.write(part, 0, n);
            }
            return all.toString("UTF-8");
        } finally {
            in.close();
        }
    }

    private static native long open();

    private static native int add(long spot, android.content.res.AssetManager assets, String name);

    private static native void close(long spot);

    private static native int paint(long spot, Bitmap picture, String recipe, float more, long seed,
            Progress progress);
}
