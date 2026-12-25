package local.cloak;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.ClipData;
import android.content.Context;
import android.content.DialogInterface;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.graphics.Insets;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.Parcelable;
import android.provider.MediaStore;
import android.text.InputType;
import android.util.TypedValue;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.RadioGroup;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONObject;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final int PICK = 1;
    private static final int ASK_NOTIFY = 2;
    private static final long REFRESH_MS = 15000;
    private static final int MOST_WAITING = 20; // the laptop's limit

    private static final Handler MAIN = new Handler(Looper.getMainLooper());
    private static final ExecutorService LIST_WORKER = Executors.newSingleThreadExecutor();
    private static boolean polling; // main thread only

    private Prefs prefs;
    private boolean mainScreen;
    private boolean visible;
    private int seenSent;

    private final Runnable tick = new Runnable() {
        @Override
        public void run() {
            poll();
            MAIN.postDelayed(this, REFRESH_MS);
        }
    };

    private final Runnable redraw = new Runnable() {
        @Override
        public void run() {
            if (!alive()) {
                return;
            }
            if (!mainScreen && prefs.paired()) {
                showMain(); // connected by the screen before this one
                Outbox.sendAll(getApplicationContext());
                poll();
            }
            render();
            if (Outbox.sentCount() != seenSent) {
                seenSent = Outbox.sentCount();
                poll();
            }
        }
    };

    // Called from any thread.
    private final Runnable onChange = new Runnable() {
        @Override
        public void run() {
            MAIN.removeCallbacks(redraw);
            MAIN.post(redraw);
        }
    };

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        prefs = new Prefs(this);
        seenSent = Outbox.sentCount();
        Background.createChannel(this);
        if (prefs.paired()) {
            showMain();
        } else {
            showConnect();
        }
        Outbox.tidy(this); // before any new photo is prepared
        boolean old = (getIntent().getFlags() & Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) != 0;
        if (state == null && !old) {
            takeShared(getIntent());
        }
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        takeShared(intent);
    }

    @Override
    protected void onStart() {
        super.onStart();
        visible = true;
        Outbox.setListener(onChange);
        if (prefs.paired()) {
            if (!mainScreen) {
                showMain(); // connected while this screen was being made
            }
            // A send cut off while the app was away is tried again.
            Outbox.sendAll(getApplicationContext());
        }
        MAIN.removeCallbacks(tick);
        MAIN.post(tick);
        render();
    }

    @Override
    protected void onStop() {
        visible = false;
        MAIN.removeCallbacks(tick);
        MAIN.removeCallbacks(redraw);
        Outbox.clearListener(onChange);
        super.onStop();
    }

    private boolean alive() {
        return !isFinishing() && !isDestroyed();
    }

    // ---- screens ----

    private void showConnect() {
        mainScreen = false;
        setContentView(R.layout.activity_connect);
        fitScreen(findViewById(R.id.root));
        findViewById(R.id.connect).setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                connect();
            }
        });
    }

    private void showMain() {
        mainScreen = true;
        setContentView(R.layout.activity_main);
        fitScreen(findViewById(R.id.root));
        Background.start(getApplicationContext());

        RadioGroup levels = findViewById(R.id.levels);
        levels.check(levelButton(prefs.level()));
        levels.setOnCheckedChangeListener(new RadioGroup.OnCheckedChangeListener() {
            @Override
            public void onCheckedChanged(RadioGroup group, int id) {
                if (id == R.id.level_clean) {
                    prefs.setLevel("clean");
                } else if (id == R.id.level_strong) {
                    prefs.setLevel("strong");
                } else {
                    prefs.setLevel("balanced");
                }
            }
        });
        findViewById(R.id.pick).setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                pickPhotos();
            }
        });
        findViewById(R.id.change).setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                confirmChange();
            }
        });
        showAddress();
        render();
    }

    private static int levelButton(String level) {
        return "clean".equals(level) ? R.id.level_clean
                : "strong".equals(level) ? R.id.level_strong : R.id.level_balanced;
    }

    /** Greys out the strengths this laptop cannot do, and moves the pick off them. */
    private void showLevels() {
        boolean all = true;
        for (String level : Words.LEVELS) {
            boolean can = prefs.offers(level);
            findViewById(levelButton(level)).setEnabled(can);
            all = all && can;
        }
        String usable = prefs.usableLevel();
        if (!usable.equals(prefs.level())) {
            // Checking the button also saves the pick.
            ((RadioGroup) findViewById(R.id.levels)).check(levelButton(usable));
        }
        findViewById(R.id.levels_note).setVisibility(all ? View.GONE : View.VISIBLE);
    }

    private void showAddress() {
        TextView laptop = findViewById(R.id.laptop);
        laptop.setText("Laptop: " + prefs.host() + ":" + prefs.port());
    }

    /** Keeps the content clear of the system bars and the keyboard. */
    private void fitScreen(View root) {
        root.setOnApplyWindowInsetsListener(new View.OnApplyWindowInsetsListener() {
            @Override
            public WindowInsets onApplyWindowInsets(View v, WindowInsets insets) {
                if (Build.VERSION.SDK_INT >= 30) {
                    Insets i = insets.getInsets(WindowInsets.Type.systemBars()
                            | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                    v.setPadding(i.left, i.top, i.right, i.bottom);
                } else {
                    v.setPadding(insets.getSystemWindowInsetLeft(),
                            insets.getSystemWindowInsetTop(),
                            insets.getSystemWindowInsetRight(),
                            insets.getSystemWindowInsetBottom());
                }
                return insets;
            }
        });
        root.requestApplyInsets();
        // The bars take the colour of the page (from Android 15 on it reaches under them by
        // itself), with dark icons on a light page. Android 10 keeps its own dark bars.
        if (Build.VERSION.SDK_INT >= 30) {
            if (Build.VERSION.SDK_INT < 35) {
                TypedValue page = new TypedValue();
                getTheme().resolveAttribute(android.R.attr.colorBackground, page, true);
                int colour = page.resourceId != 0 ? getColor(page.resourceId) : page.data;
                getWindow().setStatusBarColor(colour);
                getWindow().setNavigationBarColor(colour);
            }
            WindowInsetsController bars = getWindow().getInsetsController();
            if (bars != null) {
                boolean night = (getResources().getConfiguration().uiMode
                        & Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES;
                int light = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS
                        | WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS;
                bars.setSystemBarsAppearance(night ? 0 : light, light);
            }
        }
    }

    // ---- connecting ----

    private void connectStatus(String text, boolean busy) {
        if (mainScreen) {
            return;
        }
        ((TextView) findViewById(R.id.status)).setText(text);
        findViewById(R.id.connect).setEnabled(!busy);
    }

    /** The typed address and port (not looked up yet), or null when it makes no sense. */
    private static InetSocketAddress parseAddress(String typed) {
        String address = typed.trim();
        if (address.startsWith("https://")) {
            address = address.substring(8);
        }
        while (address.endsWith("/")) {
            address = address.substring(0, address.length() - 1);
        }
        int port = 8443;
        int colon = address.indexOf(':');
        if (colon >= 0) {
            try {
                port = Integer.parseInt(address.substring(colon + 1));
            } catch (NumberFormatException e) {
                port = -1;
            }
            address = address.substring(0, colon);
        }
        if (!address.matches("[A-Za-z0-9.\\-]+") || port < 1 || port > 65535) {
            return null;
        }
        return InetSocketAddress.createUnresolved(address, port);
    }

    private void connect() {
        InetSocketAddress typed = parseAddress(
                ((EditText) findViewById(R.id.address)).getText().toString());
        final String code = ((EditText) findViewById(R.id.code)).getText().toString().trim();
        if (typed == null) {
            connectStatus("Type the address just as your laptop shows it.", false);
            return;
        }
        if (!code.matches("[0-9]{6}")) {
            connectStatus("The code has 6 digits.", false);
            return;
        }
        final String host = typed.getHostString();
        final int finalPort = typed.getPort();
        connectStatus("Looking for your laptop...", true);
        new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    final String pin = Net.fetchPin(host, finalPort);
                    MAIN.post(new Runnable() {
                        @Override
                        public void run() {
                            askSame(host, finalPort, pin, code);
                        }
                    });
                } catch (Exception e) {
                    final String words = PlainException.words(e);
                    MAIN.post(new Runnable() {
                        @Override
                        public void run() {
                            if (alive()) {
                                connectStatus(words, false);
                            }
                        }
                    });
                }
            }
        }).start();
    }

    private void askSame(final String host, final int port, final String pin, final String code) {
        if (!alive() || mainScreen) {
            return;
        }
        new AlertDialog.Builder(this)
                .setTitle("Check your laptop")
                .setMessage(Words.fingerprint(pin)
                        + "\n\nYour laptop shows the same four groups? Then tap Yes.")
                .setCancelable(false)
                .setPositiveButton("Yes", new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface dialog, int which) {
                        pair(host, port, pin, code);
                    }
                })
                .setNegativeButton("No", new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface dialog, int which) {
                        connectStatus("Not connected. Check the address and try again.", false);
                    }
                })
                .show();
    }

    private void pair(final String host, final int port, final String pin, final String code) {
        connectStatus("Connecting...", true);
        final Context app = getApplicationContext();
        String name = (Build.MANUFACTURER + " " + Build.MODEL).trim();
        final String device = name.length() > 60 ? name.substring(0, 60) : name;
        new Thread(new Runnable() {
            @Override
            public void run() {
                String problem = null;
                try {
                    String token = new Net(host, port, pin, null).pair(code, device);
                    Prefs paired = new Prefs(app);
                    paired.savePairing(host, port, pin, token);
                    try {
                        // Before the first photo is sent, so none goes at a strength it refuses.
                        paired.setOffered(Saver.levels(Net.from(paired)));
                    } catch (IOException ignored) {
                        // Connected all the same; it is asked again with the photo list.
                    }
                } catch (Exception e) {
                    problem = PlainException.words(e);
                }
                final String words = problem;
                MAIN.post(new Runnable() {
                    @Override
                    public void run() {
                        if (!alive()) {
                            Outbox.changed(); // the screen was made anew meanwhile: tell the new one
                            return;
                        }
                        if (words != null) {
                            connectStatus(words, false);
                        } else {
                            showMain();
                            Outbox.sendAll(app);
                            poll();
                        }
                    }
                });
            }
        }).start();
    }

    private void confirmChange() {
        new AlertDialog.Builder(this)
                .setTitle("Change laptop?")
                .setMessage("This phone will forget the laptop. "
                        + "Photos still being worked on there will not come back to this phone. "
                        + "Photos not sent yet will be removed.\n\n"
                        + "Same laptop with a new address? Tap New address. Nothing is lost.")
                .setNeutralButton("New address", new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface dialog, int which) {
                        askAddress();
                    }
                })
                .setPositiveButton("Change laptop", new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface dialog, int which) {
                        Background.stop(getApplicationContext());
                        Saver.forget(prefs);
                        Outbox.forget(getApplicationContext());
                        showConnect();
                    }
                })
                .setNegativeButton("Cancel", null)
                .show();
    }

    // ---- same laptop, new address ----

    private void askAddress() {
        final EditText field = new EditText(this);
        field.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        field.setText(prefs.host() + ":" + prefs.port());
        new AlertDialog.Builder(this)
                .setTitle("New address")
                .setMessage("Type the address your laptop shows now.")
                .setView(field)
                .setPositiveButton("Use it", new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface dialog, int which) {
                        tryAddress(field.getText().toString());
                    }
                })
                .setNegativeButton("Cancel", null)
                .show();
    }

    private void tryAddress(String text) {
        final InetSocketAddress typed = parseAddress(text);
        if (typed == null) {
            message("Type the address just as your laptop shows it.");
            return;
        }
        Toast.makeText(this, "Looking for your laptop...", Toast.LENGTH_LONG).show();
        new Thread(new Runnable() {
            @Override
            public void run() {
                String seen = null;
                String problem = null;
                try {
                    seen = Net.fetchPin(typed.getHostString(), typed.getPort());
                } catch (Exception e) {
                    problem = PlainException.words(e);
                }
                final String pin = seen;
                final String words = problem;
                MAIN.post(new Runnable() {
                    @Override
                    public void run() {
                        useAddress(typed, pin, words);
                    }
                });
            }
        }).start();
    }

    /** Saves the new address only if the very same laptop answered there. */
    private void useAddress(InetSocketAddress to, String pin, String problem) {
        if (!prefs.paired()) {
            return;
        }
        if (problem == null && !prefs.pin().equals(pin)) {
            problem = "That is not the laptop you connected to. The address was not changed.";
        }
        if (problem == null) {
            prefs.savePairing(to.getHostString(), to.getPort(), pin, prefs.token());
            Saver.lastProblem = "";
        }
        if (!alive() || !mainScreen) {
            return;
        }
        if (problem != null) {
            message(problem);
            return;
        }
        showAddress();
        Outbox.sendAll(getApplicationContext());
        render();
        poll();
    }

    // ---- photos in ----

    private void pickPhotos() {
        if (Build.VERSION.SDK_INT >= 33) {
            Intent picker = new Intent(MediaStore.ACTION_PICK_IMAGES);
            picker.setType("image/*");
            picker.putExtra(MediaStore.EXTRA_PICK_IMAGES_MAX, MediaStore.getPickImagesMaxLimit());
            try {
                startActivityForResult(picker, PICK);
                return;
            } catch (ActivityNotFoundException ignored) {
                // Use the file screen below.
            }
        }
        Intent open = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        open.addCategory(Intent.CATEGORY_OPENABLE);
        open.setType("image/*");
        open.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
        try {
            startActivityForResult(open, PICK);
        } catch (ActivityNotFoundException e) {
            message("This phone has no way to pick photos. Use Share in your gallery.");
        }
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request != PICK || result != RESULT_OK || data == null) {
            return;
        }
        List<Uri> photos = new ArrayList<Uri>();
        ClipData clip = data.getClipData();
        if (clip != null) {
            for (int i = 0; i < clip.getItemCount(); i++) {
                keep(photos, clip.getItemAt(i).getUri());
            }
        } else {
            keep(photos, data.getData());
        }
        addPhotos(photos);
    }

    @SuppressWarnings("deprecation")
    private void takeShared(Intent intent) {
        String action = intent.getAction();
        List<Uri> photos = new ArrayList<Uri>();
        if (Intent.ACTION_SEND.equals(action)) {
            Parcelable one = intent.getParcelableExtra(Intent.EXTRA_STREAM);
            if (one instanceof Uri) {
                keep(photos, (Uri) one);
            }
        } else if (Intent.ACTION_SEND_MULTIPLE.equals(action)) {
            ArrayList<Parcelable> many = intent.getParcelableArrayListExtra(Intent.EXTRA_STREAM);
            if (many != null) {
                for (Parcelable p : many) {
                    if (p instanceof Uri) {
                        keep(photos, (Uri) p);
                    }
                }
            }
        } else {
            return;
        }
        // Another app chose these, so take no more than the laptop lets wait.
        int room = Math.max(0, MOST_WAITING - Outbox.waiting(this).size() - Outbox.preparing());
        if (photos.size() > room) {
            photos = new ArrayList<Uri>(photos.subList(0, room));
            message("Only " + MOST_WAITING + " photos can wait at once. The rest were not added. "
                    + "Share them again later.");
        }
        addPhotos(photos);
    }

    private static void keep(List<Uri> list, Uri uri) {
        // Only photos handed over by another app, never a plain file path.
        if (uri != null && "content".equals(uri.getScheme())) {
            list.add(uri);
        }
    }

    private void addPhotos(List<Uri> photos) {
        if (photos.isEmpty()) {
            return;
        }
        Outbox.add(this, photos, prefs.level());
        if (!mainScreen) {
            connectStatus("Your photos will be sent once you connect.", false);
        }
        if (Build.VERSION.SDK_INT >= 33 && !prefs.askedForNotifications()
                && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED) {
            prefs.setAskedForNotifications();
            requestPermissions(new String[] {Manifest.permission.POST_NOTIFICATIONS}, ASK_NOTIFY);
        }
    }

    // ---- the list ----

    private void poll() {
        if (polling || !visible || !prefs.paired()) {
            return;
        }
        polling = true;
        final Context app = getApplicationContext();
        LIST_WORKER.execute(new Runnable() {
            @Override
            public void run() {
                try {
                    Saver.sync(app);
                } finally {
                    MAIN.post(new Runnable() {
                        @Override
                        public void run() {
                            polling = false;
                            Outbox.changed();
                        }
                    });
                }
            }
        });
    }

    private static final class Row {
        String title;
        String line;
        int percent = -1; // below zero hides the bar
        String button; // null hides the button
        View.OnClickListener click;
    }

    private void render() {
        if (Outbox.busy()) {
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        } else {
            getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        }
        if (!mainScreen) {
            return;
        }
        showLevels();
        List<Row> rows = new ArrayList<Row>();
        addWaitingRows(rows);
        addJobRows(rows);
        addSavedRows(rows);

        StringBuilder status = new StringBuilder();
        if (Outbox.busy()) {
            status.append("Keep Cloak open until your photos are sent.");
        }
        int preparing = Outbox.preparing();
        if (preparing > 0) {
            addLine(status, "Getting " + preparing
                    + (preparing == 1 ? " photo ready..." : " photos ready..."));
        }
        addLine(status, Outbox.prepareError());
        addLine(status, Saver.lastProblem);
        if (status.length() == 0 && rows.isEmpty()) {
            status.append(getString(R.string.empty));
        }
        TextView statusView = findViewById(R.id.status);
        statusView.setText(status.toString());

        // Old lines are reused, so a button does not vanish under a finger.
        LinearLayout list = findViewById(R.id.jobs);
        while (list.getChildCount() > rows.size()) {
            list.removeViewAt(list.getChildCount() - 1);
        }
        while (list.getChildCount() < rows.size()) {
            list.addView(getLayoutInflater().inflate(R.layout.item_job, list, false));
        }
        for (int i = 0; i < rows.size(); i++) {
            Row row = rows.get(i);
            View view = list.getChildAt(i);
            ((TextView) view.findViewById(R.id.title)).setText(row.title);
            ((TextView) view.findViewById(R.id.line)).setText(row.line);
            ProgressBar bar = view.findViewById(R.id.bar);
            bar.setVisibility(row.percent < 0 ? View.GONE : View.VISIBLE);
            bar.setProgress(Math.max(0, row.percent));
            Button button = view.findViewById(R.id.action);
            button.setVisibility(row.button == null ? View.GONE : View.VISIBLE);
            button.setText(row.button == null ? "" : row.button);
            button.setOnClickListener(row.click);
        }
    }

    private static void addLine(StringBuilder text, String line) {
        if (line.length() > 0) {
            if (text.length() > 0) {
                text.append('\n');
            }
            text.append(line);
        }
    }

    private void addWaitingRows(List<Row> rows) {
        for (final String name : Outbox.waiting(this)) {
            Row row = new Row();
            row.title = "Photo to send (" + Words.level(Outbox.levelOf(name)) + ")";
            Integer percent = Outbox.percent(name);
            if (percent == null) {
                String error = Outbox.error(name);
                row.line = error == null ? "Not sent yet." : "Not sent. " + error;
                row.button = "Try again";
                row.click = new View.OnClickListener() {
                    @Override
                    public void onClick(View v) {
                        Outbox.again(getApplicationContext(), name);
                    }
                };
            } else if (percent < 0) {
                row.line = "Waiting to be sent.";
            } else {
                row.line = "Sending to your laptop... " + percent + "%";
                row.percent = percent;
            }
            rows.add(row);
            if (percent == null) {
                Row remove = new Row();
                remove.title = "";
                remove.line = "Do not want to send it?";
                remove.button = "Remove";
                remove.click = new View.OnClickListener() {
                    @Override
                    public void onClick(View v) {
                        Outbox.discard(getApplicationContext(), name);
                    }
                };
                rows.add(remove);
            }
        }
    }

    private void addJobRows(List<Row> rows) {
        for (final Job job : Saver.lastJobs) {
            Row row = new Row();
            row.title = Words.title(job.created, job.level);
            String left = job.etaSeconds >= 0 ? Words.timeLeft(job.etaSeconds) : "";
            if ("queued".equals(job.state)) {
                row.line = job.position <= 0 ? "Waiting for its turn."
                        : "Waiting for its turn. " + job.position
                        + (job.position == 1 ? " photo" : " photos") + " ahead of it.";
                addTo(row, left);
                row.button = "Stop and remove";
            } else if ("working".equals(job.state)) {
                row.line = job.message.length() > 0 ? job.message : "Working on it.";
                addTo(row, left);
                row.percent = (int) Math.round(Math.max(0, Math.min(1, job.progress)) * 100);
                row.button = "Stop and remove";
            } else if ("done".equals(job.state)) {
                // Stays on the list only when saving failed, so let it be removed.
                row.line = "Ready. Saving it to your gallery...";
                row.button = "Remove";
            } else {
                row.line = "Did not work. " + job.message;
                row.button = "Remove";
            }
            final boolean failed = "failed".equals(job.state);
            final boolean done = "done".equals(job.state);
            row.click = new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    if (failed) {
                        remove(job.id);
                    } else if (done) {
                        confirmRemove(job.id);
                    } else {
                        confirmStop(job.id);
                    }
                }
            };
            rows.add(row);
        }
    }

    private static void addTo(Row row, String left) {
        if (left.length() > 0) {
            row.line = row.line + "\n" + left;
        }
    }

    private void addSavedRows(List<Row> rows) {
        for (JSONObject entry : prefs.history()) {
            Row row = new Row();
            row.title = Words.title(entry.optLong("created", 0),
                    entry.optString("level", "balanced"));
            row.line = "Saved to your gallery";
            final Uri uri = Uri.parse(entry.optString("uri", ""));
            row.button = "Look at it";
            row.click = new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    Intent view = new Intent(Intent.ACTION_VIEW);
                    view.setDataAndType(uri, "image/*");
                    view.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                    try {
                        startActivity(view);
                    } catch (ActivityNotFoundException e) {
                        message("Open your gallery and look in Pictures/Cloak.");
                    }
                }
            };
            rows.add(row);
        }
    }

    private void confirmStop(final String id) {
        new AlertDialog.Builder(this)
                .setTitle("Stop this photo?")
                .setMessage("The work done on it so far will be lost.")
                .setPositiveButton("Stop it", new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface dialog, int which) {
                        remove(id);
                    }
                })
                .setNegativeButton("Keep going", null)
                .show();
    }

    private void confirmRemove(final String id) {
        new AlertDialog.Builder(this)
                .setTitle("Remove this photo?")
                .setMessage("It is not saved on this phone yet. "
                        + "It will be deleted from the laptop.")
                .setPositiveButton("Remove it", new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface dialog, int which) {
                        remove(id);
                    }
                })
                .setNegativeButton("Keep it", null)
                .show();
    }

    private void remove(final String id) {
        final Context app = getApplicationContext();
        LIST_WORKER.execute(new Runnable() {
            @Override
            public void run() {
                String problem = null;
                try {
                    Net.from(new Prefs(app)).delete(id);
                    Saver.sync(app);
                } catch (Exception e) {
                    problem = PlainException.words(e);
                }
                if (problem != null) {
                    Saver.lastProblem = problem;
                }
                Outbox.changed();
            }
        });
    }

    private void message(String text) {
        if (alive()) {
            new AlertDialog.Builder(this).setMessage(text)
                    .setPositiveButton("OK", null).show();
        }
    }
}
