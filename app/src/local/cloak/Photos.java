package local.cloak;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.ColorSpace;
import android.graphics.ImageDecoder;
import android.net.Uri;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;

/**
 * Turns a picked photo into a clean PNG. Only the pixels are kept, so hidden data such
 * as the place the photo was taken stays on the phone.
 */
final class Photos {
    private static final int LONGEST_SIDE = 4096;
    private static final long BIGGEST_FILE = 67108864L;

    private Photos() {
    }

    static void toPng(Context context, Uri uri, File target) throws IOException {
        File part = new File(target.getPath() + ".part");
        boolean done = false;
        try {
            ImageDecoder.Source source =
                    ImageDecoder.createSource(context.getContentResolver(), uri);
            Bitmap picture = ImageDecoder.decodeBitmap(source,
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
                            decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB));
                        }
                    });
            if (picture.getConfig() != Bitmap.Config.ARGB_8888) {
                Bitmap copy = picture.copy(Bitmap.Config.ARGB_8888, false);
                picture.recycle();
                if (copy == null) {
                    throw new PlainException("Could not read that photo.");
                }
                picture = copy;
            }
            while (true) {
                OutputStream out = new FileOutputStream(part);
                try {
                    if (!picture.compress(Bitmap.CompressFormat.PNG, 100, out)) {
                        throw new PlainException("Could not get that photo ready.");
                    }
                } finally {
                    out.close();
                }
                if (part.length() <= BIGGEST_FILE) {
                    break;
                }
                Bitmap smaller = Bitmap.createScaledBitmap(picture,
                        Math.max(1, picture.getWidth() * 85 / 100),
                        Math.max(1, picture.getHeight() * 85 / 100), true);
                if (smaller != picture) {
                    picture.recycle();
                    picture = smaller;
                }
            }
            picture.recycle();
            if (!part.renameTo(target)) {
                throw new PlainException("Could not get that photo ready.");
            }
            done = true;
        } catch (PlainException e) {
            throw e;
        } catch (IOException e) {
            throw new PlainException("Could not read a photo. Is the phone full?");
        } catch (RuntimeException e) {
            throw new PlainException("Could not read that photo.");
        } catch (OutOfMemoryError e) {
            throw new PlainException("That photo is too big for this phone.");
        } finally {
            if (!done) {
                part.delete();
            }
        }
    }
}
