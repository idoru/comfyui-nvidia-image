"""Art styles and backdrops for the profile-picture collection (ideas.py).

STYLES: key -> (label, family, prompt text). BACKDROPS: family -> list of background phrases.
"""
STYLES = {}


def _s(family, rows):
    for r in rows.strip().splitlines():
        k, label, text = (x.strip() for x in r.split("|"))
        STYLES[k] = (label, family, text)


_s("Anime", """
anime_modern | Modern anime | modern anime illustration, crisp line art, luminous eyes, polished cel shading with soft rim light
anime_90s | 90s anime cel | 1990s hand-painted anime cel, slightly grainy film look, bold ink lines, muted saturated colours
anime_pastel | Pastel anime | soft pastel anime illustration, airy watercolour shading, sparkling highlights, delicate line art
anime_action | Action anime | high-energy action anime key art, dramatic foreshortening, sharp shadows, glowing accents
manga_ink | Manga ink | black and white manga panel art, confident ink strokes, screentone shading
chibi | Chibi | chibi illustration, oversized head and tiny body, big shiny eyes, thick clean outlines, candy colours
storybook_anime | Painted anime film | hand-painted animated-film look, gouache backgrounds, gentle natural light, simple expressive face
""")
_s("Kawaii", """
kawaii_flat | Kawaii sticker | kawaii sticker illustration, rounded shapes, thick outlines, tiny smile, rosy blush cheeks, flat pastel colours
kawaii_3d | Kawaii 3D | adorable glossy 3D kawaii render, squishy rounded shapes, big sparkly eyes, soft studio light, pastel palette
plush | Plush toy | photograph of a handmade plush toy, soft fuzzy fabric, embroidered face, visible stitching, shallow depth of field
squishy | Vinyl toy | designer vinyl toy photograph, smooth matte plastic, simple face, collectible figure, clean studio light
gummy | Gummy candy | translucent gummy candy sculpture, glowing from within, sugar sparkle, macro photograph
""")
_s("3D", """
pixar3d | Animated-film 3D | 3D animated feature film character, expressive face, detailed soft materials, warm cinematic lighting
clay | Claymation | stop-motion clay figure, visible fingerprints in the clay, handmade miniature set, soft studio light
lowpoly | Low poly | low-poly 3D render, faceted triangular surfaces, crisp colour planes, soft ambient light
isometric | Tiny diorama | miniature tilt-shift diorama, tiny handcrafted model, soft shadows, toy-like materials
chrome | Liquid chrome | liquid chrome sculpture, iridescent mirror reflections, sleek futuristic studio render
glass | Blown glass | hand-blown coloured glass figurine, refractions and caustics, dark studio background light
""")
_s("Photo", """
photo_studio | Studio portrait | professional studio portrait photograph, 85mm lens, soft key light, crisp eyes, natural skin and fur texture
photo_golden | Golden hour photo | candid photograph at golden hour, warm backlight, creamy bokeh, 50mm lens
photo_bw | Black and white photo | dramatic black and white portrait photograph, deep contrast, fine film grain
photo_gel | Coloured gel light | editorial portrait photograph lit with magenta and cyan gels, glossy highlights, moody
photo_film | 35mm film | 35mm film snapshot, natural colours, slight grain, spontaneous expression
photo_flash | Party flash | direct-flash party snapshot, early-2000s compact camera, punchy colours, playful
photo_macro | Macro photo | extreme macro photograph, astonishing fine detail, very shallow depth of field
""")
_s("Painting", """
oil_master | Old-master oil | old-master oil painting, chiaroscuro, rich glazes, fine craquelure
impasto | Thick impasto | expressive impasto oil painting, thick palette-knife strokes, vibrant colour
watercolor | Watercolour | loose watercolour painting, blooming pigment, white paper showing through, delicate ink lines
gouache | Gouache | flat gouache illustration, visible brush texture, limited warm palette, mid-century storybook charm
ukiyoe | Woodblock print | Japanese ukiyo-e style woodblock print, flowing outlines, flat colour gradients, washi paper texture
artnouveau | Art nouveau | art nouveau illustration, ornate curving linework, floral halo, muted gold and teal
fantasy_paint | Fantasy painting | detailed digital fantasy painting, dramatic volumetric light, rich texture, epic mood
pastel_chalk | Chalk pastel | soft chalk pastel drawing on toned paper, smudged edges, glowing colour
""")
_s("Graphic", """
flat_vector | Flat vector | bold flat vector illustration, simple geometric shapes, limited palette, crisp edges
popart | Pop art | pop art screen print, halftone dots, loud primary colours, heavy outlines
comic | Comic book | vintage comic book art, inked outlines, halftone shading, punchy colours
risograph | Risograph | two-colour risograph print, misregistered layers, grainy texture, fluorescent pink and blue
linocut | Linocut | bold linocut print, carved texture marks, one or two ink colours on cream paper
bauhaus | Bauhaus geometry | Bauhaus-inspired geometric composition, circles and triangles, primary colours, flat shapes
synthwave | Synthwave | retro 1980s synthwave airbrush art, neon pink and cyan, chrome highlights, glowing horizon
lineart | One-line drawing | minimal continuous single-line drawing, elegant black line with one accent colour on off-white
sticker | Die-cut sticker | glossy die-cut sticker design, thick white contour, bright colours, playful cartoon
graffiti | Street art | spray-paint street mural, drips and overspray, bold colours on brick wall
psychedelic | Psychedelic poster | 1960s psychedelic poster art, swirling melting shapes, vibrating complementary colours
""")
_s("Pixel", """
pixel16 | 16-bit pixel art | 16-bit pixel art portrait, crisp visible square pixels, limited palette, dithering
pixel8 | Chunky pixels | chunky 32 by 32 pixel art sprite, very large square pixels, few bright colours, flat background
voxel | Voxel | voxel art built from small cubes, soft ambient occlusion, cheerful colours
""")
_s("Craft", """
felt | Needle felt | needle-felted wool sculpture, fuzzy fibres, tiny glass bead eyes, macro photograph
crochet | Crochet | crocheted amigurumi doll, chunky yarn stitches, button eyes, cosy photograph
papercut | Layered paper | layered cut-paper artwork, deep paper shadows, crisp edges, bright cardstock
embroidery | Embroidery | dense hand embroidery on linen in a hoop, satin stitch, visible threads
stainedglass | Stained glass | stained glass window, thick lead lines, jewel-toned glowing glass
mosaic | Mosaic | ancient-style mosaic of small stone and gold tiles, slightly irregular tesserae
origami | Origami | folded origami paper sculpture, crisp creases, textured paper, soft shadow
ceramic | Glazed ceramic | glossy glazed ceramic figurine, hand-painted details, small kiln imperfections
""")

BACKDROPS = {
    "Anime": ["a soft gradient sky with drifting petals", "a glowing sunset city", "a plain mint-green backdrop",
              "a starry violet night", "a bold yellow backdrop with simple speed lines", "a sunlit classroom window",
              "a pale pink backdrop", "rain-streaked neon light", "a bright summer sky with towering clouds", "a deep teal backdrop"],
    "Kawaii": ["a pastel pink backdrop", "a baby-blue backdrop with tiny clouds", "a lavender backdrop with small stars",
               "a lemon-yellow backdrop", "a mint backdrop with polka dots", "a peach backdrop", "a soft rainbow gradient",
               "a cream backdrop with tiny hearts"],
    "3D": ["a smooth coral backdrop", "a smooth teal backdrop", "a warm sunset gradient", "a deep navy backdrop",
           "a mustard-yellow backdrop", "a soft lilac backdrop", "a blurred cosy room", "a sage-green backdrop"],
    "Photo": ["a seamless grey studio backdrop", "a deep emerald backdrop", "a terracotta wall", "softly blurred city lights",
              "a dusty-blue backdrop", "a dark charcoal backdrop", "softly blurred greenery", "a saturated orange backdrop"],
    "Painting": ["a dark umber background", "a loose blue-green wash", "a glowing golden background", "a stormy sky",
                 "a deep crimson background", "a pale misty landscape", "a patterned floral background", "a moonlit blue background"],
    "Graphic": ["a solid tomato-red background", "a solid cobalt-blue background", "a solid sunny-yellow background",
                "a solid off-white background", "a solid turquoise background", "a solid hot-pink background",
                "a solid black background", "a large contrasting circle behind the head"],
    "Pixel": ["a plain dark-blue background", "a plain lilac background", "a pixel sunset", "a plain green background",
              "a pixel starfield", "a plain orange background"],
    "Craft": ["a warm cream background", "a dusty-rose background", "a deep forest-green background", "a sky-blue background",
              "a mustard background", "a soft grey background", "a dark plum background"],
}
