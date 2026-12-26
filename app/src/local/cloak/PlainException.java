package local.cloak;

import java.io.IOException;

/** A problem whose message is already in plain words and can be shown as it is. */
final class PlainException extends IOException {
    /** There is no room to save: no photo is to blame, and later it may work. */
    final boolean full;
    /** The phone could not do it just now (memory, or the AIs did not start): not the photo's fault either. */
    final boolean later;

    PlainException(String message) {
        this(message, false);
    }

    PlainException(String message, boolean full) {
        this(message, full, false);
    }

    private PlainException(String message, boolean full, boolean later) {
        super(message);
        this.full = full;
        this.later = later;
    }

    static PlainException later(String message) {
        return new PlainException(message, false, true);
    }

    /** Turns any problem into short plain words. Never returns raw exception text. */
    static String words(Throwable problem) {
        if (problem instanceof PlainException) {
            return problem.getMessage();
        }
        if (problem instanceof OutOfMemoryError) {
            return "That photo is too big for this phone.";
        }
        if (problem instanceof IOException || problem instanceof SecurityException) {
            return "Could not read that photo.";
        }
        return "Something went wrong with a photo. Please try again.";
    }
}
