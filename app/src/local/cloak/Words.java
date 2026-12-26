package local.cloak;

import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;

/** Numbers said in plain words. */
final class Words {
    private Words() {
    }

    static String photos(int count) {
        return count == 1 ? "1 photo" : count + " photos";
    }

    static String notDone(int count) {
        return Words.photos(count) + " could not be protected";
    }

    static String progress(int over, int all) {
        return "Photo " + Math.min(over + 1, all) + " of " + all;
    }

    /** About how long it still takes; nothing while that cannot be told yet. */
    static String left(long seconds) {
        if (seconds < 0) {
            return "";
        }
        if (seconds < 55) {
            return "less than a minute left";
        }
        long minutes = Math.round(seconds / 60.0);
        return minutes < 90 ? "about " + minutes + " min left"
                : "about " + Math.round(minutes / 60.0) + " hours left";
    }

    static String when(long seconds) {
        if (seconds <= 0) {
            return "Protected photo";
        }
        return new SimpleDateFormat("d MMM, HH:mm", Locale.US).format(new Date(seconds * 1000L));
    }
}
