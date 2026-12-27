package local.cloak;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.os.Bundle;
import android.service.notification.StatusBarNotification;

/** The messages at the top of the phone's screen. */
final class Notices {
    static final int WORKING = 1;
    static final int WAITING = 4;
    private static final int READY = 2;
    private static final int FAILED = 3;
    private static final String COUNT = "failed";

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

    /** `steps`: how much is done, of 1000. */
    static Notification working(Context context, int over, int all, int steps, String left) {
        Intent stop = new Intent(context, WorkService.class).setAction(WorkService.STOP);
        return start(context, "work")
                .setContentTitle("Protecting your photos")
                .setContentText(Words.progress(over, all)
                        + (left.length() == 0 ? "" : ", " + left))
                .setProgress(1000, steps, false)
                .addAction(new Notification.Action.Builder(null, "Stop",
                        PendingIntent.getService(context, 0, stop,
                                PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT))
                        .build())
                .setOnlyAlertOnce(true)
                .setOngoing(true)
                .build();
    }

    /** How it ended; `problem` says why some could not be done. */
    static void ready(Context context, int done, int failed, String problem) {
        if (done > 0) {
            show(context, READY, start(context, "ready")
                    .setContentTitle(Words.photos(done) + (done == 1 ? " is" : " are")
                            + " protected")
                    .setContentText("In your gallery, in Pictures/Cloak.")
                    .setAutoCancel(true)
                    .build());
        }
        if (failed > 0) {
            // A message of its own: the next photo that works must not hide it.
            int all = failed + stillShown(context);
            Bundle count = new Bundle();
            count.putInt(COUNT, all);
            show(context, FAILED, start(context, "ready")
                    .setContentTitle(Words.notDone(all))
                    .setContentText(problem)
                    .setStyle(new Notification.BigTextStyle().bigText(problem))
                    .addExtras(count)
                    .setAutoCancel(true)
                    .build());
        }
    }

    /** How many failed photos the message that is there already speaks of. */
    private static int stillShown(Context context) {
        try {
            for (StatusBarNotification one : context.getSystemService(NotificationManager.class)
                    .getActiveNotifications()) {
                if (one.getId() == FAILED) {
                    return one.getNotification().extras.getInt(COUNT);
                }
            }
        } catch (RuntimeException ignored) {
            // Then it speaks of the new ones only.
        }
        return 0;
    }

    /** New camera photos cannot be saved now. */
    static void waiting(Context context, String problem) {
        String words = problem.replace(" and try again", "") + " Cloak tries again by itself.";
        show(context, WAITING, start(context, "ready")
                .setContentTitle("New photos are not protected yet")
                .setContentText(words)
                .setStyle(new Notification.BigTextStyle().bigText(words))
                .setOnlyAlertOnce(true)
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
