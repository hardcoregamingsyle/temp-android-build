package local.cloak;

import java.text.SimpleDateFormat;
import java.util.Arrays;
import java.util.Collections;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/** Numbers said in plain words. */
final class Words {
    /** The strengths as the laptop calls them, the gentlest first. */
    static final List<String> LEVELS =
            Collections.unmodifiableList(Arrays.asList("clean", "balanced", "strong"));

    private Words() {
    }

    static String timeLeft(double seconds) {
        if (seconds < 60) {
            return "less than a minute left";
        }
        long minutes = Math.round(seconds / 60.0);
        long hours = minutes / 60;
        minutes = minutes % 60;
        StringBuilder text = new StringBuilder("about ");
        if (hours > 0) {
            text.append(hours).append(hours == 1 ? " hour" : " hours");
        }
        if (minutes > 0) {
            if (hours > 0) {
                text.append(' ');
            }
            text.append(minutes).append(minutes == 1 ? " minute" : " minutes");
        }
        return text.append(" left").toString();
    }

    static String level(String level) {
        if ("clean".equals(level)) {
            return "Cleanest";
        }
        if ("strong".equals(level)) {
            return "Strongest";
        }
        return "Balanced";
    }

    static String title(long createdSeconds, String level) {
        if (createdSeconds <= 0) {
            return "Photo (" + level(level) + ")";
        }
        String when = new SimpleDateFormat("d MMM, HH:mm", Locale.US)
                .format(new Date(createdSeconds * 1000L));
        return "Photo from " + when + " (" + level(level) + ")";
    }

    /** The first 16 letters and numbers, in four groups. */
    static String fingerprint(String pin) {
        String s = pin.substring(0, 16).toUpperCase(Locale.US);
        return s.substring(0, 4) + "  " + s.substring(4, 8) + "  "
                + s.substring(8, 12) + "  " + s.substring(12, 16);
    }
}
