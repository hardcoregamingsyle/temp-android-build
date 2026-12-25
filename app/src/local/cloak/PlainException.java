package local.cloak;

import java.io.IOException;
import java.security.cert.CertificateException;

import javax.net.ssl.SSLPeerUnverifiedException;

/** A problem whose message is already in plain words and can be shown as it is. */
class PlainException extends IOException {
    static final String UNREACHABLE =
            "Can't reach your laptop. Is it on, and on the same Wi-Fi?";
    static final String WRONG_LAPTOP =
            "This is not the laptop you connected to. If you set the laptop up again, tap Change laptop.";

    final int status;

    PlainException(String message) {
        this(0, message);
    }

    PlainException(int status, String message) {
        super(message);
        this.status = status;
    }

    /** Marks a certificate that does not match the one saved at pairing. */
    static final class PinMismatch extends CertificateException {
        PinMismatch() {
            super("pin");
        }
    }

    /** Turns any problem into short plain words. Never returns raw exception text. */
    static String words(Throwable problem) {
        Throwable t = problem;
        for (int i = 0; t != null && i < 10; i++) {
            if (t instanceof PlainException) {
                return t.getMessage();
            }
            if (t instanceof PinMismatch || t instanceof SSLPeerUnverifiedException) {
                return WRONG_LAPTOP;
            }
            t = t.getCause();
        }
        if (problem instanceof IOException) {
            return UNREACHABLE;
        }
        return "Something went wrong. Please try again.";
    }
}
