package local.cloak;

import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.ColorSpace;
import android.graphics.ImageDecoder;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.MediaStore;

import java.io.IOException;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;

/**
 * One photo from beginning to end: read it, add the noise, save the copy in the gallery.
 * Only the pixels are kept, so hidden data such as the place it was taken is not in the copy.
 */
final class Photos {
    static final String FOLDER = "Pictures/Cloak";
    private static final int LONGEST_SIDE = 4096;
    private static final int WORKING_SIDE = 1024; // a smaller photo is enlarged to this first
    private static final int QUALITY = 95;
    private static final long ROOM = 40 << 20; // bytes: a copy is rarely larger than 10 million

    private Photos() {
    }

    /** Returns where the protected copy is. Takes a minute or more: never call on the main thread. */
    static Uri protect(Context context, Uri photo, Strength strength, Painter.Progress progress)
            throws IOException {
        if (Environment.getExternalStorageDirectory().getUsableSpace() < ROOM) {
            throw cannotSave(); // better known before the work than after it
        }
        Bitmap picture = null;
        try {
            picture = read(context, photo);
            Painter.protect(context, picture, strength, progress);
            return save(context, picture);
        } catch (OutOfMemoryError e) {
            throw new PlainException(PlainException.words(e));
        } finally {
            if (picture != null) {
                picture.recycle();
            }
        }
    }

    /** The photo upright, as plain pixels that may be changed. */
    private static Bitmap read(Context context, Uri uri) throws IOException {
        Bitmap picture;
        try {
            picture = ImageDecoder.decodeBitmap(
                    ImageDecoder.createSource(context.getContentResolver(), uri),
                    new ImageDecoder.OnHeaderDecodedListener() {
                        @Override
                        public void onHeaderDecoded(ImageDecoder decoder,
                                ImageDecoder.ImageInfo info, ImageDecoder.Source src) {
                            int w = info.getSize().getWidth();
                            int h = info.getSize().getHeight();
                            int longer = Math.max(w, h);
                            if (longer > LONGEST_SIDE) {
                                float scale = (float) LONGEST_SIDE / longer;
                                decoder.setTargetSize(Math.max(1, Math.round(w * scale)),
                                        Math.max(1, Math.round(h * scale)));
                            }
                            decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
                            decoder.setMutableRequired(true);
                            decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB));
                        }
                    });
        } catch (IOException e) {
            throw new PlainException("Could not read that photo.");
        } catch (RuntimeException e) { // not ours to read, or no photo at all
            throw new PlainException("Could not read that photo.");
        }
        int longer = Math.max(picture.getWidth(), picture.getHeight());
        if (longer < WORKING_SIDE) {
            float scale = (float) WORKING_SIDE / longer;
            picture = swap(picture, Bitmap.createScaledBitmap(picture,
                    Math.max(1, Math.round(picture.getWidth() * scale)),
                    Math.max(1, Math.round(picture.getHeight() * scale)), true));
        }
        if (picture.hasAlpha()) { // see-through places become white
            Bitmap full = Bitmap.createBitmap(picture.getWidth(), picture.getHeight(),
                    Bitmap.Config.ARGB_8888);
            full.eraseColor(Color.WHITE);
            new Canvas(full).drawBitmap(picture, 0, 0, null);
            picture = swap(picture, full);
        }
        if (picture.getConfig() != Bitmap.Config.ARGB_8888 || !picture.isMutable()) {
            picture = swap(picture, picture.copy(Bitmap.Config.ARGB_8888, true));
        }
        if (Build.VERSION.SDK_INT >= 34) {
            // Some cameras add a second, clean little picture for bright screens: it must not stay.
            picture.setGainmap(null);
        }
        return picture;
    }

    private static Bitmap swap(Bitmap old, Bitmap next) throws PlainException {
        if (next == null) {
            old.recycle();
            throw new PlainException("Could not read that photo.");
        }
        if (next != old) {
            old.recycle();
        }
        return next;
    }

    private static Uri save(Context context, Bitmap picture) throws IOException {
        String stamp = new SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(new Date());
        ContentValues values = new ContentValues();
        values.put(MediaStore.MediaColumns.DISPLAY_NAME, "cloak_" + stamp + ".jpg");
        values.put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg");
        values.put(MediaStore.MediaColumns.RELATIVE_PATH, FOLDER);
        values.put(MediaStore.MediaColumns.IS_PENDING, 1);
        ContentResolver resolver = context.getContentResolver();
        Uri uri = null;
        boolean done = false;
        try {
            uri = resolver.insert(MediaStore.Images.Media.getContentUri(
                    MediaStore.VOLUME_EXTERNAL_PRIMARY), values);
            if (uri == null) {
                throw cannotSave();
            }
            OutputStream out = resolver.openOutputStream(uri);
            if (out == null) {
                throw cannotSave();
            }
            boolean written;
            try {
                written = picture.compress(Bitmap.CompressFormat.JPEG, QUALITY, out);
            } finally {
                out.close();
            }
            if (!written) {
                throw cannotSave();
            }
            ContentValues finished = new ContentValues();
            finished.put(MediaStore.MediaColumns.IS_PENDING, 0);
            resolver.update(uri, finished, null, null);
            done = true;
            return uri;
        } catch (IOException e) {
            throw cannotSave();
        } catch (RuntimeException e) {
            throw cannotSave();
        } finally {
            if (!done && uri != null) {
                try {
                    resolver.delete(uri, null, null);
                } catch (RuntimeException ignored) {
                    // The system removes unfinished files by itself later.
                }
            }
        }
    }

    private static PlainException cannotSave() {
        return new PlainException("Could not save the photo. Is the phone full?", true);
    }
}
