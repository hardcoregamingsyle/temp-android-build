package local.cloak;

import android.content.Context;
import android.net.Uri;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Photos waiting to be sent. Each one is a PNG file in the cache until the laptop has it,
 * so a failed send can be tried again. The file name ends with the chosen strength.
 */
final class Outbox {
    // Two threads, so a slow upload never holds up copying a newly picked photo.
    private static final ExecutorService PREPARER = Executors.newSingleThreadExecutor();
    private static final ExecutorService SENDER = Executors.newSingleThreadExecutor();
    private static final AtomicInteger COUNTER = new AtomicInteger();

    // Guarded by Outbox.class. Percent is -1 while a photo waits its turn.
    private static final Map<String, Integer> sending = new HashMap<String, Integer>();
    private static final Map<String, String> errors = new HashMap<String, String>();
    private static int preparing;
    private static int sent;
    private static String prepareError = "";
    private static Runnable listener;
    private static int forgotten; // goes up on each change of laptop
    private static boolean tidied;

    private Outbox() {
    }

    static synchronized void setListener(Runnable next) {
        listener = next;
    }

    static synchronized void clearListener(Runnable old) {
        if (listener == old) {
            listener = null;
        }
    }

    static void changed() {
        Runnable now;
        synchronized (Outbox.class) {
            now = listener;
        }
        if (now != null) {
            now.run();
        }
    }

    static synchronized int preparing() {
        return preparing;
    }

    static synchronized int sentCount() {
        return sent;
    }

    static synchronized boolean busy() {
        return preparing > 0 || !sending.isEmpty();
    }

    static synchronized String prepareError() {
        return prepareError;
    }

    /** null when not being sent, -1 when waiting, else 0 to 100. */
    static synchronized Integer percent(String name) {
        return sending.get(name);
    }

    static synchronized String error(String name) {
        return errors.get(name);
    }

    private static File folder(Context context) {
        File dir = new File(context.getCacheDir(), "outbox");
        dir.mkdirs();
        return dir;
    }

    static List<String> waiting(Context context) {
        List<String> names = new ArrayList<String>();
        String[] all = folder(context).list();
        if (all != null) {
            Arrays.sort(all);
            for (String name : all) {
                if (name.endsWith(".png")) {
                    names.add(name);
                }
            }
        }
        return names;
    }

    static String levelOf(String name) {
        if (name.endsWith("_clean.png")) {
            return "clean";
        }
        if (name.endsWith("_strong.png")) {
            return "strong";
        }
        return "balanced";
    }

    /** Once per app start: removes half-written copies left by a killed app. */
    static void tidy(Context context) {
        final Context app = context.getApplicationContext();
        synchronized (Outbox.class) {
            if (tidied) {
                return;
            }
            tidied = true;
        }
        // Only this thread writes these files, so none is being written now.
        PREPARER.execute(new Runnable() {
            @Override
            public void run() {
                File[] all = folder(app).listFiles();
                if (all != null) {
                    for (File file : all) {
                        if (file.getName().endsWith(".part")) {
                            file.delete();
                        }
                    }
                }
            }
        });
    }

    /** Removes every photo not sent yet, so none goes to a different laptop. */
    static void forget(Context context) {
        synchronized (Outbox.class) {
            forgotten++;
            errors.clear();
            prepareError = "";
        }
        for (String name : waiting(context)) {
            new File(folder(context), name).delete();
        }
        changed();
    }

    /** Gets each photo ready straight away, while the app may still read it, then sends. */
    static void add(Context context, List<Uri> photos, final String level) {
        final Context app = context.getApplicationContext();
        final int before;
        synchronized (Outbox.class) {
            before = forgotten;
            preparing += photos.size();
            prepareError = "";
        }
        for (final Uri uri : photos) {
            PREPARER.execute(new Runnable() {
                @Override
                public void run() {
                    String name = System.currentTimeMillis() + "_"
                            + (1000 + COUNTER.incrementAndGet()) + "_" + level + ".png";
                    boolean ready = false;
                    try {
                        Photos.toPng(app, uri, new File(folder(app), name));
                        ready = true;
                    } catch (Exception e) {
                        synchronized (Outbox.class) {
                            prepareError = PlainException.words(e);
                        }
                    }
                    if (ready) {
                        boolean dropped;
                        synchronized (Outbox.class) {
                            dropped = before != forgotten;
                        }
                        if (dropped) {
                            new File(folder(app), name).delete();
                        } else {
                            send(app, name);
                        }
                    }
                    synchronized (Outbox.class) {
                        preparing--;
                    }
                    changed();
                }
            });
        }
        changed();
    }

    static void sendAll(Context context) {
        for (String name : waiting(context)) {
            send(context, name);
        }
    }

    /** "Try again": a photo at a strength the laptop cannot do goes at one it can do. */
    static void again(Context context, String name) {
        Prefs prefs = new Prefs(context);
        String level = levelOf(name);
        String next = name;
        if (!prefs.offers(level)) {
            next = name.substring(0, name.length() - (level + ".png").length())
                    + prefs.usableLevel() + ".png";
        }
        synchronized (Outbox.class) {
            if (sending.containsKey(name)) {
                return;
            }
            if (!next.equals(name) && !new File(folder(context), name)
                    .renameTo(new File(folder(context), next))) {
                next = name;
            }
            errors.remove(name);
        }
        send(context, next);
    }

    static void send(Context context, final String name) {
        final Context app = context.getApplicationContext();
        synchronized (Outbox.class) {
            if (sending.containsKey(name)) {
                return;
            }
            sending.put(name, -1);
            errors.remove(name);
        }
        SENDER.execute(new Runnable() {
            @Override
            public void run() {
                upload(app, name);
            }
        });
        changed();
    }

    private static void upload(Context app, final String name) {
        File file = new File(folder(app), name);
        try {
            if (!file.exists()) {
                return;
            }
            Prefs prefs = new Prefs(app);
            if (!prefs.paired()) {
                throw new PlainException("Connect to your laptop first.");
            }
            String level = levelOf(name);
            if (!prefs.offers(level)) {
                throw new PlainException("Your laptop cannot do " + Words.level(level)
                        + " yet. Tap Try again to send it as "
                        + Words.level(prefs.usableLevel()) + ".");
            }
            progress(name, 0);
            Net.from(prefs).upload(file, level, new Net.Progress() {
                @Override
                public void percent(int value) {
                    progress(name, value);
                }
            });
            file.delete();
            synchronized (Outbox.class) {
                sent++;
            }
        } catch (Exception e) {
            synchronized (Outbox.class) {
                errors.put(name, PlainException.words(e));
            }
        } finally {
            synchronized (Outbox.class) {
                sending.remove(name);
            }
            changed();
        }
    }

    private static void progress(String name, int value) {
        synchronized (Outbox.class) {
            sending.put(name, value);
        }
        changed();
    }

    static void discard(Context context, String name) {
        synchronized (Outbox.class) {
            if (sending.containsKey(name)) {
                return;
            }
            errors.remove(name);
        }
        new File(folder(context), name).delete();
        changed();
    }
}
