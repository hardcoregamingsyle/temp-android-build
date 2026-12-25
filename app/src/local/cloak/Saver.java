package local.cloak;

import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.net.Uri;
import android.provider.MediaStore;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;

import javax.net.ssl.HttpsURLConnection;

/** Reads the job list, puts finished photos in the gallery, then clears them on the laptop. */
final class Saver {
    private static final Object LOCK = new Object();

    /** What the laptop said last, for the screen. */
    static volatile List<Job> lastJobs = new ArrayList<Job>();
    static volatile String lastProblem = "";
    private static int laptop; // goes up each time the phone forgets its laptop

    private Saver() {
    }

    /** Forgets the laptop. An answer of it that is still on its way changes nothing after this. */
    static synchronized void forget(Prefs prefs) {
        laptop++;
        prefs.forgetPairing();
        lastJobs = new ArrayList<Job>();
        lastProblem = "";
    }

    private static synchronized int laptop() {
        return laptop;
    }

    /** Keeps what the laptop said (null = nothing new), unless the phone forgot it meanwhile. */
    private static synchronized void keep(int from, Prefs prefs, List<String> levels,
            List<Job> jobs, String problem) {
        if (from != laptop) {
            return;
        }
        if (levels != null) {
            prefs.setOffered(levels);
        }
        if (jobs != null) {
            lastJobs = jobs;
        }
        if (problem != null) {
            lastProblem = problem;
        }
    }

    /** Returns how many photos were newly saved. Never call on the main thread. */
    static int sync(Context context) {
        synchronized (LOCK) {
            Context app = context.getApplicationContext();
            Prefs prefs = new Prefs(app);
            int from = laptop(); // before the address is read
            if (!prefs.paired()) {
                return 0;
            }
            int saved = 0;
            try {
                Net net = Net.from(prefs);
                keep(from, prefs, levels(net), null, null);
                List<Job> show = new ArrayList<Job>();
                String problem = "";
                for (Job job : net.jobs()) {
                    if (!"done".equals(job.state)) {
                        show.add(job);
                        continue;
                    }
                    try {
                        if (!prefs.isSaved(job.id)) {
                            Uri uri = save(app, net, job.id);
                            prefs.addSaved(job.id, uri.toString(), job.level, job.created);
                            saved++;
                        }
                        net.delete(job.id);
                    } catch (IOException e) {
                        problem = PlainException.words(e);
                        if (!prefs.isSaved(job.id)) {
                            show.add(job);
                        }
                    }
                }
                keep(from, prefs, null, show, problem);
            } catch (IOException e) {
                keep(from, prefs, null, null, PlainException.words(e));
            } catch (RuntimeException e) {
                keep(from, prefs, null, null, PlainException.words(e));
            }
            return saved;
        }
    }

    /** Which strengths can the laptop do? None named = an older helper: then all stay open. */
    static List<String> levels(Net net) throws IOException {
        try {
            return net.levels();
        } catch (PlainException e) {
            if (e.status != 404) {
                throw e;
            }
            return new ArrayList<String>();
        }
    }

    private static Uri save(Context app, Net net, String id) throws IOException {
        HttpsURLConnection c = net.result(id);
        try {
            String type = c.getContentType();
            boolean png = type != null && type.startsWith("image/png");
            long expected = c.getContentLengthLong();
            String stamp = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());

            ContentValues values = new ContentValues();
            values.put(MediaStore.MediaColumns.DISPLAY_NAME,
                    "cloak_" + stamp + (png ? ".png" : ".jpg"));
            values.put(MediaStore.MediaColumns.MIME_TYPE, png ? "image/png" : "image/jpeg");
            values.put(MediaStore.MediaColumns.RELATIVE_PATH, "Pictures/Cloak");
            values.put(MediaStore.MediaColumns.IS_PENDING, 1);

            ContentResolver resolver = app.getContentResolver();
            Uri uri;
            try {
                uri = resolver.insert(MediaStore.Images.Media.getContentUri(
                        MediaStore.VOLUME_EXTERNAL_PRIMARY), values);
            } catch (RuntimeException e) {
                throw cannotSave();
            }
            if (uri == null) {
                throw cannotSave();
            }
            boolean done = false;
            try {
                copy(c.getInputStream(), resolver, uri, expected);
                ContentValues finished = new ContentValues();
                finished.put(MediaStore.MediaColumns.IS_PENDING, 0);
                resolver.update(uri, finished, null, null);
                done = true;
                return uri;
            } catch (RuntimeException e) {
                throw cannotSave();
            } finally {
                if (!done) {
                    try {
                        resolver.delete(uri, null, null);
                    } catch (RuntimeException ignored) {
                        // The system removes unfinished files by itself later.
                    }
                }
            }
        } finally {
            c.disconnect();
        }
    }

    private static void copy(InputStream in, ContentResolver resolver, Uri uri, long expected)
            throws IOException {
        try {
            OutputStream out;
            try {
                out = resolver.openOutputStream(uri);
            } catch (IOException e) {
                throw cannotSave();
            }
            if (out == null) {
                throw cannotSave();
            }
            long total = 0;
            try {
                byte[] buffer = new byte[65536];
                int n;
                while ((n = in.read(buffer)) != -1) {
                    try {
                        out.write(buffer, 0, n);
                    } catch (IOException e) {
                        throw cannotSave();
                    }
                    total += n;
                }
            } finally {
                try {
                    out.close();
                } catch (IOException e) {
                    throw cannotSave();
                }
            }
            if (total == 0 || (expected >= 0 && total != expected)) {
                throw new PlainException("The photo did not arrive whole. It will be tried again.");
            }
        } finally {
            in.close();
        }
    }

    private static PlainException cannotSave() {
        return new PlainException("Could not save the photo. Is the phone full?");
    }
}
