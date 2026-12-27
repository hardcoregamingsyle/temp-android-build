package local.cloak;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;

/** The phone was restarted, or the app updated: new camera photos are watched for again. */
public final class Restart extends BroadcastReceiver {
    @Override
    public void onReceive(Context context, Intent intent) {
        String what = intent.getAction();
        if (Intent.ACTION_BOOT_COMPLETED.equals(what)
                || Intent.ACTION_MY_PACKAGE_REPLACED.equals(what)) {
            if (Intent.ACTION_MY_PACKAGE_REPLACED.equals(what)) {
                new Prefs(context).forgetPhone();
            }
            NewPhotos.resume(context.getApplicationContext());
        }
    }
}
