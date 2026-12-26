package local.cloak;

import android.content.Context;
import android.graphics.Bitmap;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.security.SecureRandom;

/** The noise itself: a small network (assets/painter.bin) run by the C code in app/native. */
final class Painter {
    private static final int FINE = 0;
    private static final int BAD_PHOTO = 1;

    private static boolean ready; // the C code is loaded
    private static long net; // 0 = not read yet
    private static final SecureRandom CHANCE = new SecureRandom();

    private Painter() {
    }

    /** Adds the noise to the picture where it lies. One photo at a time, whoever asks. */
    static synchronized void protect(Context context, Bitmap picture, float strength)
            throws IOException {
        if (!ready) {
            try {
                System.loadLibrary("painter");
            } catch (UnsatisfiedLinkError e) {
                throw new PlainException("This app does not work on this kind of phone.");
            }
            ready = true;
        }
        if (net == 0) {
            net = open(network(context));
            if (net == 0) {
                throw new PlainException("Cloak could not start its noise maker. Restart the phone. "
                        + "If that does not help, install the app again.");
            }
        }
        // Where the fake patches lie: another place in every photo. The number is never kept.
        int said = paint(net, picture, strength, CHANCE.nextLong());
        if (said == BAD_PHOTO) {
            throw new PlainException("This photo is too narrow to work on.");
        }
        if (said != FINE) {
            throw new PlainException("That photo is too big for this phone.");
        }
    }

    /** Gives the memory back while there is nothing to do. */
    static synchronized void rest() {
        if (net != 0) {
            close(net);
            net = 0;
        }
    }

    private static byte[] network(Context context) throws IOException {
        InputStream in = context.getAssets().open("painter.bin");
        try {
            ByteArrayOutputStream all = new ByteArrayOutputStream(1 << 23);
            byte[] part = new byte[65536];
            int n;
            while ((n = in.read(part)) != -1) {
                all.write(part, 0, n);
            }
            return all.toByteArray();
        } finally {
            in.close();
        }
    }

    private static native long open(byte[] file);

    private static native void close(long net);

    private static native int paint(long net, Bitmap picture, float strength, long seed);
}
