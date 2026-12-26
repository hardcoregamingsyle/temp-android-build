package local.cloak;

import android.content.Context;
import android.graphics.Bitmap;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.security.SecureRandom;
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
    }

    /** The work was stopped on purpose. */
    static final class Stopped extends IOException {
    }

    private static final int FINE = 0;
    private static final int BAD_PHOTO = 1;
    private static final int NO_MEMORY = 2;
    private static final int STOPPED = 4;
    private static final String FOLDER = "looks/";

    // One photo at a time, whoever asks, in the order they came. It guards what follows.
    private static final ReentrantLock TURN = new ReentrantLock(true);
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
        if (spot == 0) {
            wake(context);
        }
        // What the looks see is another secret in every photo. The number is never kept.
        int said = paint(spot, picture, recipe + ";looks=" + strength.looks(recipe), strength.more,
                CHANCE.nextLong(), progress);
        if (said == STOPPED) {
            throw new Stopped();
        }
        if (said == BAD_PHOTO) {
            throw new PlainException("This photo is too narrow to work on.");
        }
        if (said == NO_MEMORY) {
            throw new PlainException("The phone has too little memory free for this. "
                    + "Close other apps and try again.");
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
        boolean fine = false;
        try {
            StringBuilder rest = new StringBuilder();
            String[] names = new String[0];
            for (String word : text(context, FOLDER + "recipe.txt").trim().split(";")) {
                if (word.startsWith("ais=")) {
                    names = word.substring(4).split("\\+");
                } else {
                    rest.append(rest.length() == 0 ? "" : ";").append(word);
                }
            }
            fine = names.length > 0;
            for (String name : names) {
                fine = fine && add(next, context.getAssets(), FOLDER + "look_" + name + ".onnx");
            }
            recipe = rest.toString();
        } finally {
            if (!fine) {
                close(next);
            }
        }
        if (!fine) {
            throw cannotStart();
        }
        spot = next;
    }

    private static PlainException cannotStart() {
        return new PlainException("Cloak could not start its noise maker. Restart the phone. "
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

    private static native boolean add(long spot, android.content.res.AssetManager assets, String name);

    private static native void close(long spot);

    private static native int paint(long spot, Bitmap picture, String recipe, float more, long seed,
            Progress progress);
}
