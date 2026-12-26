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

    static String when(long seconds) {
        if (seconds <= 0) {
            return "Protected photo";
        }
        return new SimpleDateFormat("d MMM, HH:mm", Locale.US).format(new Date(seconds * 1000L));
    }
}
