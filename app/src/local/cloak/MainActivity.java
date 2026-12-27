package local.cloak;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.app.job.JobScheduler;
import android.content.ActivityNotFoundException;
import android.content.ClipData;
import android.content.ComponentName;
import android.content.DialogInterface;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.graphics.Bitmap;
import android.graphics.Insets;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Parcelable;
import android.provider.MediaStore;
import android.provider.Settings;
import android.util.Size;
import android.util.TypedValue;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.widget.Button;
import android.widget.CompoundButton;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.RadioGroup;
import android.widget.Switch;
import android.widget.TextView;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final int PICK = 1;
    private static final int ASK_NOTIFY = 2;
    private static final int ASK_GALLERY = 3;
    private static final int KEEP_RUNNING = 4;
    private static final int MOST_AT_ONCE = 100; // that is already hours of work

    private final ExecutorService loader = Executors.newSingleThreadExecutor();
    private final Map<String, Bitmap> small = new HashMap<String, Bitmap>();
    private final Set<String> gone = new HashSet<String>(); // no longer in the gallery

    private Prefs prefs;
    private String shown = ""; // the list as it is on the screen
    private boolean lostSight; // new photos were to be protected, but Cloak may not see them any more
    private int missedShown; // new photos that could not be protected, as the screen says it now
    private boolean shortSeen; // that the phone stopped picked photos is on the screen
    private boolean resumed; // the screen is before the person, with nothing over it

    private final Runnable redraw = new Runnable() {
        @Override
        public void run() {
            if (!isFinishing() && !isDestroyed()) {
                render();
            }
        }
    };

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        prefs = new Prefs(this);
        if (prefs.forgetLaptop()) {
            leaveLaptop();
        }
        setContentView(R.layout.activity_main);
        Painter.lookBack(this);
        if (Painter.little(this)) {
            TextView little = findViewById(R.id.little);
            little.setText(Painter.small(this) ? R.string.little : R.string.short_of_memory);
            little.setVisibility(View.VISIBLE);
        }
        fitScreen(findViewById(R.id.root));
        buttons();
        NewPhotos.resume(this);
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
        if (prefs.since() > 0 && !NewPhotos.allowed(this)) { // the phone or its owner took the right away
            NewPhotos.turnOff(this);
            ((Switch) findViewById(R.id.by_itself)).setChecked(false);
            lostSight = true;
        }
        WorkService.setListener(redraw);
        gone.clear();
        small.clear(); // copies may have been deleted meanwhile: looked at again
        shown = "";
        render();
    }

    @Override
    protected void onResume() {
        super.onResume();
        WorkService.tellLost(this); // here: after what the photo picker brought back was taken
        resumed = true;
        WorkService.inFront(true);
        render();
    }

    @Override
    protected void onPause() {
        resumed = false; // also when the photo picker lies over the screen
        WorkService.inFront(false);
        super.onPause();
    }

    @Override
    protected void onStop() {
        WorkService.setListener(null);
        if (!isChangingConfigurations()) {
            markRead();
        }
        super.onStop();
    }

    /** What the screen says now about photos not protected has been read: not to be said again. */
    private void markRead() {
        prefs.forgetMissed(missedShown);
        missedShown = 0;
        if (shortSeen) {
            prefs.setStoppedShort(0);
            shortSeen = false;
        }
    }

    @Override
    protected void onDestroy() {
        loader.shutdown();
        super.onDestroy();
    }

    /** Version 0.2 sent photos to a laptop: its checks and its unsent copies go. */
    private void leaveLaptop() {
        getSystemService(JobScheduler.class).cancel(1);
        File[] unsent = new File(getCacheDir(), "outbox").listFiles();
        if (unsent != null) {
            for (File file : unsent) {
                file.delete();
            }
        }
    }

    // ---- the screen ----

    private void buttons() {
        findViewById(R.id.pick).setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                pickPhotos();
            }
        });
        findViewById(R.id.stop).setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                WorkService.stop();
            }
        });
        findViewById(R.id.share_new).setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                share(WorkService.made());
            }
        });
        findViewById(R.id.safer).setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                new AlertDialog.Builder(MainActivity.this)
                        .setTitle(R.string.safer)
                        .setMessage(getText(R.string.safer_steps))
                        .setPositiveButton("OK", null)
                        .show();
            }
        });
        findViewById(R.id.licences).setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                try {
                    message(Painter.text(MainActivity.this, "licences.txt"));
                } catch (IOException ignored) {
                    // It is one of the app's own files: always there.
                }
            }
        });
        RadioGroup strengths = findViewById(R.id.strengths);
        Strength strength = prefs.strength();
        strengths.check(strength == Strength.GENTLE ? R.id.gentle
                : strength == Strength.STRONG ? R.id.strong : R.id.normal);
        strengths.setOnCheckedChangeListener(new RadioGroup.OnCheckedChangeListener() {
            @Override
            public void onCheckedChanged(RadioGroup group, int id) {
                prefs.setStrength(id == R.id.gentle ? Strength.GENTLE
                        : id == R.id.strong ? Strength.STRONG : Strength.NORMAL);
            }
        });
        Switch byItself = findViewById(R.id.by_itself);
        byItself.setChecked(NewPhotos.on(this));
        byItself.setOnCheckedChangeListener(new CompoundButton.OnCheckedChangeListener() {
            @Override
            public void onCheckedChanged(CompoundButton button, boolean on) {
                if (on == NewPhotos.on(MainActivity.this)) {
                    return;
                }
                if (!on) {
                    NewPhotos.turnOff(MainActivity.this);
                    render();
                } else if (NewPhotos.allowed(MainActivity.this)) {
                    turnOn();
                } else if (Build.VERSION.SDK_INT >= 34) {
                    requestPermissions(new String[] {NewPhotos.permission(),
                            Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED}, ASK_GALLERY);
                } else {
                    requestPermissions(new String[] {NewPhotos.permission()}, ASK_GALLERY);
                }
            }
        });
    }

    private void turnOn() {
        lostSight = false;
        NewPhotos.turnOn(this);
        askForMessages();
        keepRunning();
        render();
    }

    /** Phones switch off what an app not opened for months does, unless told not to. Said once. */
    private void keepRunning() {
        if (Build.VERSION.SDK_INT < 30 || prefs.toldToKeepRunning()
                || getPackageManager().isAutoRevokeWhitelisted()) {
            return;
        }
        prefs.setToldToKeepRunning();
        final Intent settings = new Intent(Build.VERSION.SDK_INT >= 31
                ? Settings.ACTION_APPLICATION_DETAILS_SETTINGS : Intent.ACTION_AUTO_REVOKE_PERMISSIONS,
                Uri.fromParts("package", getPackageName(), null));
        new AlertDialog.Builder(this)
                .setMessage("Phones pause apps that nobody opens for a few months. So that new photos stay "
                        + "protected, turn off the setting about unused apps on the next screen.")
                .setPositiveButton("Open", new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface dialog, int which) {
                        try {
                            startActivityForResult(settings, KEEP_RUNNING);
                        } catch (ActivityNotFoundException ignored) {
                            // This phone has no such screen.
                        }
                    }
                })
                .setNegativeButton("Not now", null)
                .show();
    }

    @Override
    public void onRequestPermissionsResult(int request, String[] names, int[] answers) {
        super.onRequestPermissionsResult(request, names, answers);
        if (request != ASK_GALLERY) {
            return;
        }
        if (NewPhotos.allowed(this)) {
            turnOn();
            return;
        }
        ((Switch) findViewById(R.id.by_itself)).setChecked(false);
        new AlertDialog.Builder(this)
                .setMessage("Cloak has to see your photos for this. In the settings, open Permissions, then "
                        + (Build.VERSION.SDK_INT >= 34 ? "Photos and videos, and choose Always allow all."
                        : Build.VERSION.SDK_INT >= 33 ? "Photos and videos, and choose Allow."
                        : Build.VERSION.SDK_INT >= 30 ? "Files and media, and choose Allow."
                        : "Storage, and turn it on.")
                        + " Then come back and turn the switch on again.")
                .setPositiveButton("Settings", new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface dialog, int which) {
                        startActivity(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                                Uri.fromParts("package", getPackageName(), null)));
                    }
                })
                .setNegativeButton("Not now", null)
                .show();
    }

    private void render() {
        boolean busy = WorkService.busy();
        StringBuilder status = new StringBuilder();
        if (WorkService.stopping()) {
            status.append("Stopping");
        } else if (busy) {
            String left = WorkService.left();
            status.append(Words.progress(WorkService.over(), WorkService.all()))
                    .append(left.length() == 0 ? "" : ", ").append(left)
                    .append("\nYou can leave the app meanwhile.");
        }
        if (WorkService.problem().length() > 0) {
            status.append(status.length() > 0 ? "\n" : "").append(WorkService.problem());
        }
        if (lostSight) {
            status.append(status.length() > 0 ? "\n" : "")
                    .append("New photos are no longer protected: Cloak may not see them. Turn the switch on again.");
        }
        // Said here too: the message about it may not have been allowed to appear.
        if (NewPhotos.on(this) && prefs.cameraProblem().length() > 0) {
            status.append(status.length() > 0 ? "\n" : "").append("New photos wait. ")
                    .append(prefs.cameraProblem().replace(" and try again", ""))
                    .append(" Cloak tries again by itself.");
        }
        int stoppedShort = prefs.stoppedShort();
        boolean sayShort = stoppedShort > 0 && !busy;
        // (the service's own words say it too, while the app has lived since)
        if (sayShort && !WorkService.problem().contains("after a few hours")) {
            status.append(status.length() > 0 ? "\n" : "")
                    .append("The phone stopped the work after a few hours. ")
                    .append(Words.photos(stoppedShort)).append(stoppedShort == 1 ? " was" : " were")
                    .append(" not protected. Pick ").append(stoppedShort == 1 ? "it" : "them").append(" again.");
        }
        int missed = prefs.missed();
        if (missed > 0) {
            status.append(status.length() > 0 ? "\n" : "")
                    .append(missed == 1 ? "1 new photo could not be protected. Pick it above to try again."
                            : missed + " new photos could not be protected. Pick them above to try again.");
        }
        if (resumed) { // what is drawn behind the photo picker has not been read
            shortSeen = sayShort;
            missedShown = missed;
        }
        TextView line = findViewById(R.id.status);
        line.setText(status);
        line.setVisibility(status.length() == 0 ? View.GONE : View.VISIBLE);
        ProgressBar bar = findViewById(R.id.bar);
        bar.setVisibility(busy ? View.VISIBLE : View.GONE);
        bar.setProgress(WorkService.steps());
        findViewById(R.id.stop).setVisibility(
                busy && !WorkService.stopping() ? View.VISIBLE : View.GONE);

        int fresh = 0;
        for (Uri one : WorkService.made()) {
            if (!gone.contains(one.toString())) {
                fresh++;
            }
        }
        Button shareNew = findViewById(R.id.share_new);
        shareNew.setVisibility(busy || fresh == 0 ? View.GONE : View.VISIBLE);
        shareNew.setText("Share the " + (fresh == 1 ? "protected photo" : fresh + " protected photos"));

        List<Prefs.Made> made = new ArrayList<Prefs.Made>();
        StringBuilder now = new StringBuilder();
        for (Prefs.Made one : prefs.made()) {
            if (!gone.contains(one.uri)) {
                made.add(one);
                now.append(one.uri).append('\n');
            }
        }
        findViewById(R.id.empty).setVisibility(made.isEmpty() ? View.VISIBLE : View.GONE);
        if (now.toString().equals(shown)) {
            return;
        }
        shown = now.toString();
        LinearLayout list = findViewById(R.id.photos);
        list.removeAllViews();
        for (Prefs.Made one : made) {
            list.addView(row(one, list));
        }
    }

    private View row(final Prefs.Made one, LinearLayout list) {
        View view = getLayoutInflater().inflate(R.layout.item_photo, list, false);
        final Uri uri = Uri.parse(one.uri);
        ((TextView) view.findViewById(R.id.title)).setText(one.less.length() > 0
                ? Words.when(one.created) + ", " + one.less : Words.when(one.created));
        view.findViewById(R.id.look).setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                look(uri);
            }
        });
        view.findViewById(R.id.share).setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                share(Collections.singletonList(uri));
            }
        });
        final ImageView picture = view.findViewById(R.id.picture);
        Bitmap ready = small.get(one.uri);
        if (ready != null) {
            picture.setImageBitmap(ready);
        } else {
            loader.execute(new Runnable() {
                @Override
                public void run() {
                    Bitmap loaded = null;
                    try {
                        if (NewPhotos.inGallery(MainActivity.this, uri)) { // not in the bin either
                            loaded = getContentResolver().loadThumbnail(uri, new Size(192, 192), null);
                        }
                    } catch (Exception ignored) {
                        // Deleted from the gallery, most likely.
                    }
                    final Bitmap found = loaded;
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            if (found == null) {
                                gone.add(one.uri);
                                redraw.run();
                            } else {
                                small.put(one.uri, found);
                                picture.setImageBitmap(found);
                            }
                        }
                    });
                }
            });
        }
        return view;
    }

    private void look(Uri uri) {
        Intent view = new Intent(Intent.ACTION_VIEW);
        view.setDataAndType(uri, "image/*");
        view.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        try {
            startActivity(view);
        } catch (ActivityNotFoundException e) {
            message("Open your gallery and look in " + Photos.FOLDER + ".");
        }
    }

    private void share(List<Uri> asked) {
        List<Uri> photos = new ArrayList<Uri>(); // without the copies thrown away since they were made
        for (Uri photo : asked) {
            if (NewPhotos.inGallery(this, photo)) {
                photos.add(photo);
            } else {
                gone.add(photo.toString());
            }
        }
        if (photos.size() < asked.size()) {
            render(); // their rows go, and the count on the button
        }
        if (photos.isEmpty()) {
            if (!asked.isEmpty()) {
                message(asked.size() == 1 ? "That copy is not in the gallery any more."
                        : "Those copies are not in the gallery any more.");
            }
            return;
        }
        Intent send = new Intent(photos.size() == 1 ? Intent.ACTION_SEND
                : Intent.ACTION_SEND_MULTIPLE);
        send.setType("image/jpeg");
        ClipData clip = ClipData.newRawUri("photos", photos.get(0));
        for (int i = 1; i < photos.size(); i++) {
            clip.addItem(new ClipData.Item(photos.get(i)));
        }
        if (photos.size() == 1) {
            send.putExtra(Intent.EXTRA_STREAM, photos.get(0));
        } else {
            send.putParcelableArrayListExtra(Intent.EXTRA_STREAM, new ArrayList<Uri>(photos));
        }
        send.setClipData(clip);
        send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        Intent chooser = Intent.createChooser(send, null);
        chooser.putExtra(Intent.EXTRA_EXCLUDE_COMPONENTS,
                new ComponentName[] {new ComponentName(this, MainActivity.class)});
        startActivity(chooser);
    }

    /** Keeps the content clear of the system bars. */
    private void fitScreen(View root) {
        root.setOnApplyWindowInsetsListener(new View.OnApplyWindowInsetsListener() {
            @Override
            public WindowInsets onApplyWindowInsets(View v, WindowInsets insets) {
                if (Build.VERSION.SDK_INT >= 30) {
                    Insets i = insets.getInsets(WindowInsets.Type.systemBars()
                            | WindowInsets.Type.displayCutout());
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

    // ---- photos in ----

    private void pickPhotos() {
        markRead(); // from Android 13 on the screen is only covered for this, not left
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
        if (photos.size() > MOST_AT_ONCE) {
            photos = photos.subList(0, MOST_AT_ONCE);
            message("Only the first " + MOST_AT_ONCE + " photos were taken. Pick the rest again later.");
        }
        WorkService.start(this, photos, prefs.strength());
        askForMessages();
    }

    /** Asked once: may the app say when photos are ready? */
    private void askForMessages() {
        if (Build.VERSION.SDK_INT >= 33 && !prefs.askedForNotifications()
                && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED) {
            prefs.setAskedForNotifications();
            requestPermissions(new String[] {Manifest.permission.POST_NOTIFICATIONS}, ASK_NOTIFY);
        }
    }

    private void message(String text) {
        new AlertDialog.Builder(this).setMessage(text).setPositiveButton("OK", null).show();
    }
}
