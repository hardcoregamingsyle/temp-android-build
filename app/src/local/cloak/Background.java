package local.cloak;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.job.JobInfo;
import android.app.job.JobScheduler;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;

/** The check that runs while the app is closed, and its "ready" message. */
final class Background {
    private static final int JOB_ID = 1;
    private static final String CHANNEL = "ready";

    private Background() {
    }

    static void start(Context context) {
        try {
            JobScheduler scheduler = context.getSystemService(JobScheduler.class);
            if (scheduler == null || scheduler.getPendingJob(JOB_ID) != null) {
                return;
            }
            JobInfo info = new JobInfo.Builder(JOB_ID,
                    new ComponentName(context, FetchService.class))
                    .setPeriodic(15L * 60L * 1000L)
                    .setRequiredNetworkType(JobInfo.NETWORK_TYPE_ANY)
                    .setPersisted(true)
                    .build();
            scheduler.schedule(info);
        } catch (RuntimeException ignored) {
            // The app still fetches photos while it is open.
        }
    }

    static void stop(Context context) {
        JobScheduler scheduler = context.getSystemService(JobScheduler.class);
        if (scheduler != null) {
            scheduler.cancel(JOB_ID);
        }
    }

    static void createChannel(Context context) {
        NotificationManager manager = context.getSystemService(NotificationManager.class);
        if (manager != null) {
            manager.createNotificationChannel(new NotificationChannel(CHANNEL,
                    context.getString(R.string.channel_name),
                    NotificationManager.IMPORTANCE_DEFAULT));
        }
    }

    static void tellReady(Context context) {
        createChannel(context);
        NotificationManager manager = context.getSystemService(NotificationManager.class);
        if (manager == null) {
            return;
        }
        PendingIntent open = PendingIntent.getActivity(context, 0,
                new Intent(context, MainActivity.class),
                PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
        Notification note = new Notification.Builder(context, CHANNEL)
                .setSmallIcon(R.drawable.ic_notify)
                .setContentTitle("Your protected photo is ready")
                .setContentText("It is in your gallery, in Pictures/Cloak.")
                .setContentIntent(open)
                .setAutoCancel(true)
                .build();
        try {
            manager.notify(1, note);
        } catch (SecurityException ignored) {
            // Messages are not allowed. The photo is saved all the same.
        }
    }
}
