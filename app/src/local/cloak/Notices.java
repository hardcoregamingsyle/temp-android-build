package local.cloak;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;

/** The messages at the top of the phone's screen. */
final class Notices {
    static final int WORKING = 1;
    private static final int READY = 2;

    private Notices() {
    }

    private static void channels(Context context) {
        NotificationManager manager = context.getSystemService(NotificationManager.class);
        manager.createNotificationChannel(new NotificationChannel("work",
                context.getString(R.string.channel_work), NotificationManager.IMPORTANCE_LOW));
        manager.createNotificationChannel(new NotificationChannel("ready",
                context.getString(R.string.channel_ready), NotificationManager.IMPORTANCE_DEFAULT));
    }

    private static Notification.Builder start(Context context, String channel) {
        channels(context);
        return new Notification.Builder(context, channel)
                .setSmallIcon(R.drawable.ic_notify)
                .setContentIntent(PendingIntent.getActivity(context, 0,
                        new Intent(context, MainActivity.class),
                        PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT));
    }

    static Notification working(Context context, int over, int all) {
        return start(context, "work")
                .setContentTitle("Protecting your photos")
                .setContentText(Words.progress(over, all))
                .setProgress(all, over, false)
                .setOnlyAlertOnce(true)
                .setOngoing(true)
                .build();
    }

    /** How it ended; `problem` says why some could not be done. */
    static void ready(Context context, int done, int failed, String problem) {
        if (done + failed == 0) {
            return;
        }
        String title = done == 0 ? Words.notDone(failed)
                : Words.photos(done) + (done == 1 ? " is" : " are") + " protected"
                + (failed > 0 ? ", " + failed + " not" : "");
        show(context, READY, start(context, "ready")
                .setContentTitle(title)
                .setContentText(failed > 0 ? problem : "In your gallery, in Pictures/Cloak.")
                .setAutoCancel(true)
                .build());
    }

    static void clear(Context context, int id) {
        context.getSystemService(NotificationManager.class).cancel(id);
    }

    static void show(Context context, int id, Notification note) {
        try {
            context.getSystemService(NotificationManager.class).notify(id, note);
        } catch (SecurityException ignored) {
            // Messages are not allowed. The photos are saved all the same.
        }
    }
}
