package local.cloak;

import android.app.job.JobParameters;
import android.app.job.JobService;
import android.content.Context;

/** Fetches finished photos while the app is closed. */
public class FetchService extends JobService {
    @Override
    public boolean onStartJob(final JobParameters params) {
        final Context app = getApplicationContext();
        new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    if (Saver.sync(app) > 0) {
                        Background.tellReady(app);
                    }
                    Outbox.changed();
                } finally {
                    jobFinished(params, false);
                }
            }
        }).start();
        return true;
    }

    @Override
    public boolean onStopJob(JobParameters params) {
        // The next round is at most a little later.
        return false;
    }
}
