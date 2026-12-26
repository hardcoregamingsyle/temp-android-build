package local.cloak;

/** The three choices on the screen: how loud the noise may be, and how long is worked on it. */
enum Strength {
    GENTLE(0.7f, 1.0f),
    NORMAL(1.0f, 1.0f),
    STRONG(1.0f, 4.0f);

    /** Times the noise it was tested with. */
    final float more;
    /** Times the looks of the recipe. */
    private final float patience;

    Strength(float more, float patience) {
        this.more = more;
        this.patience = patience;
    }

    int looks(String recipe) {
        int looks = 64;
        for (String word : recipe.split(";")) {
            if (word.startsWith("looks=")) {
                looks = Integer.parseInt(word.substring(6));
            }
        }
        return Math.round(looks * patience);
    }

    static Strength of(String name) {
        for (Strength one : values()) {
            if (one.name().equals(name)) {
                return one;
            }
        }
        return NORMAL;
    }
}
