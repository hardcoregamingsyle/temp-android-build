package local.cloak;

import java.io.IOException;

/** A problem whose message is already in plain words and can be shown as it is. */
final class PlainException extends IOException {
    PlainException(String message) {
        super(message);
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
