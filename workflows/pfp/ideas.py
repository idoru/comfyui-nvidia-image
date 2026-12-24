"""The idea bank of the profile-picture collection: 40 collections of 20 subjects.

Each block: "# id | label | vibe tags | style keys" then one subject per line. render.py renders every
subject four times, each time in another of the block's styles, on another backdrop, by another model.
All characters are invented; no existing characters, brands or real people.
"""
TEXT = """
# snacks | Kawaii snacks | cute kawaii funny | kawaii_flat kawaii_3d plush squishy felt crochet chibi gummy clay embroidery
a tiny onigiri rice ball with a seaweed blanket, dozing
a strawberry mochi with a shy blush and a leaf hat
a boba milk tea cup whose tapioca pearls are little smiling faces
a smug slice of pepperoni pizza wearing sunglasses
a melting soft-serve ice cream cone trying to stay brave
a proud croissant in a tiny beret
a pair of cherries holding hands on one stem
a steaming dumpling relaxing in a bamboo bath
a startled fried egg with a wobbly yolk face
a stack of pancakes with a butter-pat hat and syrup hair
a ramen bowl with a cat made of noodles peeking out
a pink frosted donut astronaut with sprinkles
a grumpy lemon with puckered lips
an avocado half hugging its own stone
a slice of watermelon with a missing-tooth grin
a hot chocolate mug with a marshmallow snowman soaking inside
a tiny taco with a moustache and a lime hat
a purple sweet potato in knitted socks
a cupcake with a cherry bow, winking
a triangular sandwich in pyjamas, yawning
# babyanimals | Pocket-sized animals | cute kawaii cozy | kawaii_flat kawaii_3d plush felt watercolor pixar3d chibi crochet photo_studio gouache
a baby red panda peeking over a knitted scarf
a round hamster with both cheeks full of sunflower seeds
a duckling wearing a frog-shaped rain hat
a sleepy koala hugging a pencil
a baby hedgehog holding a single raspberry
a fluffy white bunny with one floppy ear and round glasses
a baby otter clutching its favourite pebble
a fennec fox kit with absurdly large ears
a little seal pup wrapped in a blanket burrito
a baby elephant blowing bubbles from its trunk
a chinchilla covered in dust-bath powder, delighted
a piglet in yellow wellington boots
a baby sloth smiling upside down
a tiny bat wrapped in its own wings like a cloak
a guinea pig with wild windswept hair
a lamb with a daisy crown
a baby penguin in a red bobble hat
a squirrel in an oversized hoodie with an acorn pocket
a calf with a heart-shaped spot on its forehead
a quokka grinning straight at the camera
# chibis | Chibi crew | cute kawaii anime | chibi kawaii_flat kawaii_3d squishy anime_pastel pixel16 crochet sticker clay
a girl with sky-blue twin tails holding a giant pencil like a sword
a boy in a shark hoodie with the hood's teeth framing his face
a girl with round glasses and a stack of books on her head
a sleepy student in a cat-ear nightcap with a bubble at their nose
a tiny baker with flour on her cheeks and a rolling pin
a boy with fluffy green hair and a sprout growing out of it
a little witch whose hat is far too big
a tiny knight in a saucepan helmet
a girl with brown skin and star-shaped puffs holding a glowing wand
a boy in a dinosaur onesie roaring with great seriousness
a tiny detective with a magnifying glass enlarging one eye
a girl in a hijab patterned with clouds, holding a paper plane
a mini rock star with a spiky red mohawk and a huge guitar
a gardener with a watering can and a bee on his nose
a girl in an astronaut helmet full of stars
a tiny barista balancing three cups
a boy wearing giant headphones, eyes closed, humming
a girl with pink bob hair wrapped in a strawberry cape
a tiny ninja hiding very badly behind a leaf
a child king with a paper crown and a juice box
# heroes | Anime protagonists | anime cool | anime_modern anime_action storybook_anime anime_pastel manga_ink anime_90s comic fantasy_paint
a silver-haired swordswoman with a red scarf and a scar over one eyebrow
a cheerful boy with messy orange hair, a bandage on his nose and a fierce grin
a quiet archer with long black hair and violet eyes, wind in her sleeves
a young man with lightning crackling through his white-streaked dark hair
a dark-skinned alchemist girl with golden eyes and glowing flasks
a stoic samurai with a straw hat casting his eyes in shadow
a fire-haired girl mid-laugh with embers floating around her
a boy with heterochromia and a raven perched on his shoulder
a student council president with sharp glasses and a sharper smile
a freckled mechanic girl with goggles pushed into her teal hair
a gentle giant with a shaved head and a kitten on his shoulder
a masked courier with wind-blown grey hair and a glowing satchel
a girl with short white hair and fox ears, smirking
a tired hero in a torn cape drinking canned coffee
a brown-skinned pilot with curly hair and a patched flight jacket
a calm shrine guardian with paper talismans swirling behind her
a delinquent with slicked-back blond hair and an unexpectedly kind look
an ice mage with frosted eyelashes and breath like mist
a princess who has cut her own hair short and holds the dagger
a boy made partly of shadow, one eye glowing blue
# retroanime | Retro anime nights | anime retro cool | anime_90s synthwave anime_modern manga_ink risograph pixel16 anime_action
a city-pop singer with feathered brown hair and big earrings at a seaside highway
a space bounty hunter with a toothpick and a crumpled collar
a mecha pilot in a white and teal flight suit, helmet under arm
a woman in red sunglasses driving a convertible at dusk
a synth player with a purple bob lit by equaliser bars
a cyber detective with a trench coat and one mechanical eye
a lonely android girl in the rain holding a transparent umbrella
a motorcycle rider with a star-painted helmet visor up
a radio DJ with a moustache and huge headphones at 2 a.m.
a roller-skating girl with a high ponytail and leg warmers
a captain with a silver beard and a battered starship cap
a magical idol with lavender curls and a vintage microphone
a hacker girl with cassette tapes braided into her hair
an arcade champion chewing gum, coloured light on his face
a tennis ace with a headband and a blazing stare
a moon princess with waist-long silver hair and a crescent earring
a surfer with sun-bleached hair and a tiny dog on the board
a vampire in a disco with a wide-collared shirt
a red-haired karate fighter woman in a torn blue gi, sweat flying, half smiling
a girl with green hair gazing out of a night-train window
# magical | Magical girls, boys and others | anime cute fantasy | anime_pastel anime_modern chibi artnouveau stainedglass kawaii_3d anime_90s papercut
a magical girl powered by thunderstorms, with a lightning-bolt tiara
a magical boy with rose-gold armour and a wand shaped like a key
a candy magician with lollipop buttons and cotton-candy hair
a silver-haired moonlit magical girl with black lace gloves and an owl familiar
a library guardian whose ribbons are lines of floating bookmarks
an ocean-themed magical girl with shell pauldrons and bubble orbs
a magical grandmother in full sparkle transformation, thrilled
a clockwork magical girl with gear-shaped pupils
a sunflower knight with petal epaulettes and a warm smile
a magical girl with a prosthetic crystal arm
a nebula sorcerer whose hair is a drifting galaxy
a tea-party enchantress with a floating teapot
a frost prince with snowflake earrings
a magical girl with vitiligo and butterfly wings
a rainbow archer with prismatic braids
a tiny dragon-themed magical boy with horn barrettes
a shadow idol with a black-heart staff and a wink
a cherry blossom duelist with petals trailing from her sword
a star mechanic magical girl with a wrench wand
a honeybee magical girl with amber goggles
# pros | Serious professionals | serious elegant | photo_studio photo_bw photo_golden photo_film oil_master pastel_chalk flat_vector photo_gel
a confident Black woman in her forties with close-cropped hair and a navy blazer
a silver-haired East Asian man in a charcoal turtleneck, calm direct gaze
a South Asian woman in her thirties with a long dark braid and a cream silk shirt
a bearded Middle Eastern man with round tortoiseshell glasses and a tweed jacket
a red-haired woman in her fifties with laugh lines and an emerald blouse
a young Latino man with neat curls and a rust-coloured knit polo
a woman in a slate-grey hijab with a subtle smile and a tailored coat
a broad-shouldered Pacific Islander man with greying temples and a linen shirt
a non-binary person with an undercut, one silver earring and a black shirt buttoned to the top
an older white man with a neatly trimmed white beard and a denim shirt
a tall Nigerian man in a crisp white shirt, arms folded, amused
a Korean woman with a blunt bob and a structured burgundy jacket
a Sikh man in a deep blue turban and a grey suit
an Indigenous woman with long silver-streaked hair and turquoise earrings
a young woman with Down syndrome in a bright yellow blazer, beaming
a bald woman with bold eyebrows and a black roll-neck
a freckled man with auburn stubble and a forest-green overshirt
a Vietnamese grandmother executive with pearl earrings and a steely look
a mixed-race woman with a cloud of natural curls and thin gold glasses
a man with a salt-and-pepper goatee using a sleek wheelchair, confident posture
# editorial | Bold editorial portraits | serious cool elegant | photo_gel photo_studio popart impasto photo_flash psychedelic photo_bw risograph
a model with freckles and orange eyeliner shaped like flames
a man with a shaved head painted half gold
a woman with an enormous sculptural collar of folded paper
a person with mirrored sunglasses reflecting a desert
a woman with a sky-blue afro dotted with tiny white flowers
a man in a transparent raincoat with droplets on his lashes
a model with geometric black eyeliner and a severe silver bob
a man with a living moss beard
a woman with cracked porcelain makeup filled with gold seams
a dancer with a red veil caught mid-motion across the face
a person with a fluorescent green buzz cut and a vintage fur coat
twins with matching bowl cuts, one laughing and one solemn
a woman with pearls stuck along her cheekbones like tears
a man wearing oversized square glasses with yellow lenses
a model with braids woven with copper wire
a person with a newspaper hat and a fearless stare
a woman with butterfly-shaped shadows falling across her face
a man with blue-dyed curls and a pink satin shirt
a model with a monocle made of ice
a person with heavy-lidded eyes and lipstick smudged on purpose
# noir | Film noir | serious mysterious retro | photo_bw comic manga_ink oil_master linocut gouache clay
a weary private detective with venetian-blind shadows across his face
a femme fatale lighting a match beneath a wide-brimmed hat
a jazz trumpeter in smoke with closed eyes
a getaway driver with leather gloves on the wheel
a nightclub singer with a sequinned dress and a secret
a hard-boiled cat detective in a fedora
a crooked card dealer raising one eyebrow
a telephone operator who has heard far too much
a reporter with a pencil behind her ear and rain on her coat
an old boxer with a bent nose and sad eyes
a safecracker listening with a stethoscope
a mysterious twin in a train-compartment mirror
a coroner with round glasses and dry humour
a pigeon informant in a tiny trench coat
a night watchman with a lantern under his chin
a spy with an eyepatch and perfect lipstick
a duck with a fedora and a grudge
a chess hustler half in shadow
a lounge pianist with a cracked smile
a forger with ink-stained fingers and a magnifying loupe
# catjobs | Cats with careers | funny cute | photo_studio pixar3d oil_master gouache anime_modern felt comic pixel16 watercolor crochet
a ginger cat as a ship's captain with a tiny brass telescope
a grey tabby barista in an apron, judging your order
a black cat as a tarot reader with a velvet shawl
a fluffy white Persian as a ruthless chief executive in a power suit
a tuxedo cat conducting an orchestra
a calico cat mechanic covered in smudges with a spanner
a Siamese fashion critic in round dark glasses
a sphynx cat in a warm turtleneck teaching philosophy
a chubby orange cat as a sushi chef, staring at the fish
a Maine Coon lumberjack in checked flannel
a tabby cat judge in a powdered wig
a kitten astronaut with a goldfish-bowl helmet
a cat librarian shushing with one paw
a one-eyed cat pirate with a gold hoop
a cat DJ with neon headphones
a cat programmer asleep on a warm keyboard
a cat beekeeper behind a net veil
a cat firefighter in a shiny red helmet
a cat professor with chalk dust on its whiskers
a cat wedding officiant crying happy tears
# dogs | Very good dogs | cute funny | photo_studio photo_golden pixar3d watercolor popart plush clay flat_vector photo_flash impasto
a corgi in aviator goggles with ears streaming in the wind
a dachshund in a striped turtleneck looking refined
a golden retriever with a tennis ball in its mouth and no thoughts
a pug in a velvet smoking jacket
a border collie with intense eyes and a whistle
a shiba inu with a smug sideways glance
a greyhound in a jewelled snood
a bulldog with a daisy tucked behind one ear
a poodle with lilac-dyed curls and cat-eye glasses
a husky mid-howl in a bandana
a chihuahua in a tiny leather jacket, furious
a bernese mountain dog with snow on its nose
a scruffy terrier with one ear up and a stolen sock
a dalmatian in a bow tie with a heart-shaped spot
a basset hound in a detective cap, very sad
a samoyed that looks like a smiling cloud
a three-legged mutt in a superhero cape
a whippet wrapped up to the chin in a blanket
an old labrador with a white muzzle and wise eyes
a komondor whose cords cover everything but a nose
# dapper | Regal beasts | funny elegant serious | oil_master photo_studio fantasy_paint artnouveau pixar3d linocut embroidery impasto
a lion in a velvet doublet with a ruff collar
an octopus in a monocle and top hat, very composed
a stag admiral with medals hanging from his antlers
a hippopotamus dressed as a duchess with a pearl choker
a rhinoceros in a charcoal three-piece suit
a flamingo socialite with a feather boa
a badger baron with a pocket watch
a giraffe in four stacked bow ties
a walrus general with a waxed moustache
a panther in a midnight silk robe
a camel ambassador with a jewelled sash
a moose in a cosy academic gown
an armadillo knight polished to a shine
a white swan wearing a tiny empress's crown, merciless stare
a capybara viscount, unbothered, with an orange on its head
a goat poet in a loose cravat
a zebra in a pinstripe suit facing the wrong way
a tortoise judge older than the law
a wolf in a wool overcoat with the collar up
a raccoon count with stolen rings on every finger
# party | Fantasy adventuring party | fantasy cool | fantasy_paint anime_modern oil_master pixel16 comic stainedglass clay storybook_anime lowpoly
a dwarf blacksmith with a braided copper beard full of tiny hammers
an elf ranger with moss-green eyes and an owl on her shoulder
a half-orc bard with a lute and a flower behind one ear
a tiefling warlock with curled horns and violet fire in her palm
a gnome inventor with six stacked lenses on his face
a halfling thief grinning with a stolen crown askew
a paladin with dark skin and dented golden armour catching the dawn
a druid whose beard is home to a family of wrens
a goblin accountant with a quill and a suspicious look
a blind oracle with constellations painted over closed eyes
a barbarian grandmother with a battle-axe and knitted shawl
a lizardfolk monk meditating in a steam of incense
a necromancer with a friendly skeleton hand on her shoulder
a centaur, human torso on a horse's body, with a braided mane and travel scarf
a plague doctor herbalist with dried lavender in the beak
a fairy mercenary with ragged moth wings
a minotaur chef with a cleaver and a kind face
a knight whose helmet is full of wildflowers
a stone golem with a birds' nest in its chest
a mushroom-capped wizard blowing spores like smoke rings
# cyberpunk | Neon and chrome | cool serious | photo_gel synthwave anime_modern pixel16 comic chrome graffiti anime_90s lowpoly
a netrunner with fibre-optic dreadlocks glowing turquoise
a street medic with a red-cross visor and tired eyes
a noodle vendor with a mechanical arm and steam on his glasses
a courier with a holographic tattoo crawling up her neck
a corporate ghost in a white suit with a glitching face
an old woman hacker with a dozen tiny screens for a necklace
a neon monk with circuit patterns on his shaved head
a bouncer with a chrome jaw and a pink umbrella
a punk with a transparent skull plate showing lights
a cyborg ballerina with porcelain face panels
a fixer in a fur collar, coins orbiting one finger
a kid with a homemade drone shaped like a moth
a cyber geisha with a fan made of light
a bartender with four robotic arms mid-pour
a rebel broadcaster with static for eyes
a bike racer with an LED grin painted on her mask
an augmented falconer with a steel falcon
a rain-soaked android realising it can cry
a smuggler with iridescent snakeskin jacket and gold teeth
a detective with a barcode scar and a paper notebook
# robots | Robots with feelings | cute funny cool | pixar3d clay photo_studio isometric flat_vector lowpoly gouache voxel kawaii_3d papercut
a boxy rust-orange robot holding a dandelion
a tall lamp-headed robot bending down curiously
a toaster robot whose eyebrows are slices of toast
a retired war robot covered in ivy and songbirds
a spherical white robot with one huge blue eye
a nervous robot with a question mark on its chest screen
a robot made from old radios, smiling with its dial
a robot chef with a whisk hand and a burnt apron
a tiny vacuum robot wearing a birthday hat
a brass robot monk with a candle in its chest
a robot gardener with a greenhouse dome for a head
a robot grandma knitting with her antenna
a glum robot under its own little raincloud
a disco robot covered in mirror tiles
a robot with a fishbowl head and a happy goldfish pilot
a paper-bag robot drawn on with marker, worn by confidence alone
a mail-delivery robot with stamps all over its face
a transparent robot with visible rainbow wiring
a robot boxer with dented red gloves
a robot learning to wink and getting it wrong
# space | Astronauts and aliens | cool cute | pixar3d anime_modern photo_studio risograph synthwave gouache kawaii_3d oil_master voxel papercut
an astronaut with a garden growing inside the helmet
an astronaut with a cat asleep against the visor
a purple alien with three eyes and a polite smile
an alien tourist with a camera and a sun hat
a cosmonaut whose visor reflects a birthday cake
a squid-faced alien diplomat in ceremonial robes
an astronaut blowing a pink bubble-gum planet
a tiny green alien peeking out of a coffee mug
an alien made of soft coral with bioluminescent freckles
an astronaut with sunflowers strapped to her backpack
a moon with a sleepy face in a nightcap
a crystalline alien with prismatic cheeks
an astronaut monkey saluting
a star-whale calf with constellations on its skin
an alien punk with glowing antennae piercings
a lost astronaut playing a ukulele
a green octopus-like alien grandma wearing a knitted jumper with eight sleeves
a black-hole person with a glowing accretion-disc hairstyle
a Martian cowboy with a dusty bubble helmet
the planet Saturn with a lady's face, its rings worn like a wide-brimmed hat
# monsters | Friendly monsters | cute funny | pixar3d clay plush kawaii_flat gouache felt sticker voxel crochet squishy
a shaggy mustard-yellow monster with antlers and tiny spectacles
a three-eyed tangerine blob with braces on its teeth
a swamp monster with a water lily as a bow
a monster made entirely of lost socks
a furry pink monster with seven mismatched teeth
a closet monster who is scared of children
a lava monster trying to hold an ice cream
a two-headed monster disagreeing with itself
a slime with a spoon and a bowl inside it
a yeti with a hair dryer and perfect volume
a monster with a garden of teeth, politely smiling
a dust-bunny monster with long lashes
a moth monster in love with a light bulb
a horned monster in a cosy cable-knit jumper
a spaghetti monster with meatball eyes
a tiny monster wearing a much bigger monster's hat
a sea monster with a rubber ring around its neck
a monster whose mouth is on its tummy, whistling
an inkblot monster leaving small handprints
a cactus monster who wants a hug
# gothic | Gothic and spooky | spooky elegant cool | oil_master photo_bw anime_modern artnouveau stainedglass linocut fantasy_paint glass manga_ink
a vampire countess with garnet eyes and a lace collar
a pale boy with antlers and candle wax dripping from the tips
a raven-haired widow with a black parasol of feathers
a ghost bride with moths for a veil
a skeleton in a velvet suit holding a red rose
a witch with silver freckles like stars and a black cat on her hat
a werewolf aristocrat mid-change, buttoning a cufflink
a banshee opera singer in full song
a doll with one cracked eye and a knowing smile
a grave keeper with a lantern and a crow
a pumpkin-headed gentleman in a ruffled cravat
a medusa with sleepy emerald snakes
a mummy with gold jewellery showing through the linen
a haunted mirror with a girl's reflection smiling first
a necklace-wearing spider queen with eight dark eyes
a phantom pianist with half a porcelain mask
a black swan with ruby eyes and a thorn crown
a lighthouse ghost made of fog and lamplight
a gargoyle with a chipped ear and ivy scarf
a death's-head moth person with powdery wings
# myth | Myths retold | fantasy elegant serious | mosaic fantasy_paint stainedglass artnouveau ukiyoe oil_master embroidery anime_modern ceramic
a sun goddess with skin of warm bronze and a corona for hair
a kitsune with nine pale tails fanned behind her
a river god with carp swimming through his beard
a young Anansi-inspired trickster with eight-strand golden braids
a thunder deity laughing behind storm drums
a phoenix mid-rebirth with ember feathers
a jaguar spirit with starry black fur
a selkie woman wearing a hood made from a grey seal's head and skin
a fluffy griffin chick with an eagle's head and lion cub's body, trying to look majestic
a moon rabbit pounding rice cakes
a winter crone with icicle braids
a faun playing pipes with blossom in his curls
a sphinx with a lion's body, wings and a woman's face raising one eyebrow
a sea dragon king with pearl whiskers
a Valkyrie with swan feathers in her pale braids
an Egyptian-style cat goddess with gold earrings
a forest spirit with a bark mask and glowing eyes
a three-legged sun crow in a ring of fire
a siren with fish-scale cheeks singing into a seashell microphone
a small god of lost keys, wearing a crown and beard made of old keys
# dragons | Dragons of all sizes | fantasy cute cool | fantasy_paint pixar3d kawaii_3d stainedglass origami felt ukiyoe ceramic glass lowpoly
a teacup dragon asleep in peppermint tea
a pearl-white dragon with rose-petal scales
a dragon librarian guarding one overdue book
a chubby baby dragon sneezing a smoke ring
an ancient emerald dragon with a mossy beard
a dragon made of autumn leaves
a neon gecko-like dragon with sticky toes
a dragon hoarding colourful buttons
a storm dragon with lightning between its horns
a cloud dragon with a cotton-soft mane
a lava dragon with cracked obsidian skin
a dragon with butterfly wings sipping nectar
a black dragon wearing reading glasses
a dragon pup with a melted marshmallow on a stick
a jade river dragon with golden whiskers
a candy-striped dragon with a sugar crystal crest
a frost dragon with breath-fogged scales
a two-tone orange dragon giving serious side-eye
a paper-lantern dragon glowing from inside
a feathered dragon preening like a parrot
# office | Desk objects with opinions | funny cute | kawaii_3d clay flat_vector pixar3d sticker kawaii_flat papercut comic isometric
a rubber duck in a headset who has heard all your bugs
a stapler with a toothy overconfident grin
an exhausted coffee mug with droopy half-closed eyes
a sticky note having an existential crisis
a mechanical keyboard key with a proud little face
a potted succulent wearing a lanyard
a tangled cable knot with dizzy eyes
a poorly laptop with a face, wrapped in a blanket with a thermometer in its mouth
a calculator smugly certain of the answer
an office printer with a scheming face, paper sticking out like a tongue
an hourglass with a politely panicking face
a red ballpoint pen with a face and one raised eyebrow
a bent metal paperclip with a tiny face, stretching in a yoga pose
a desk lamp looking embarrassed about its spotlight
a spreadsheet cell made into a cheerful square fellow
an orange traffic cone with a stern face, wearing a manager's tie
a battery at one percent, sweating
a tiny cardboard box with a brave face and tape bandage
an empty office swivel chair with a thrilled face, mid-spin
a whiteboard marker with a face, fainting dramatically because it has run dry
# mushrooms | Plants and mushroom folk | cute cozy fantasy | storybook_anime gouache felt watercolor clay embroidery artnouveau kawaii_flat pixar3d crochet
a toadstool gentleman with a spotted red cap and tiny cane
a shy fern girl uncurling her fronds
a grumpy cactus in a too-small pot
a mushroom family peeking from under one cap
a sunflower with sunglasses soaking up light
a monstera-leaf-haired boy with dew on his face
a bonsai elder with a twisting trunk beard
a dandelion child with hair blowing away as wishes
a venus flytrap with lipstick and charm
a lavender sprite with sleepy half-closed eyes
a bluebell flower with a face, ringing its own little bells
a sprouting onion crying happy tears
a moss-covered stone with a gentle smile
a glowing blue mushroom lantern keeper
a pink tulip flower with a face, dancing as a ballerina with petals for a tutu
a wise old oak with an owl for a monocle
a seedling wearing its shell as a helmet
a pumpkin vine king
a lotus floating with a calm closed-eyed face
a chilli pepper with fiery attitude
# sea | Under the sea | cute cool | watercolor pixar3d glass kawaii_3d ukiyoe photo_macro papercut plush stainedglass psychedelic
an axolotl with pink frilly gills and a wide smile
a pufferfish holding its breath in protest
a jellyfish with a lampshade-like glowing bell
a hermit crab living in a teapot
a manta ray gliding with a freckled belly
a seahorse with a fancy curled moustache
an anglerfish reading by its own light
a narwhal with a donut on its tusk
a cuttlefish changing colours nervously
a sea turtle with a coral garden on its shell
a mermaid with deep brown skin and kelp-green locs
a clownfish looking deeply unimpressed
a nudibranch dressed for carnival
a shark with a toothbrush and excellent teeth
a starfish with a tiny sheriff badge shape on its arm
a blobfish having a good day
a sea otter queen with an urchin crown
a deep-sea diver with an octopus hugging the helmet
a manatee with a lettuce leaf hat
a lobster in boxing stance
# bugs | Bugs and tiny critters | cute cool | photo_macro felt gouache pixar3d embroidery kawaii_flat papercut glass risograph artnouveau
a jumping spider with huge glossy eyes and raindrop hat
a fluffy bumblebee dusted in pollen
a snail with a tiny cottage for a shell
a ladybird in a spotted raincoat
a moth with fur collar and feathery antennae
a praying mantis doing karate
a rhinoceros beetle in lacquered armour
a caterpillar wearing eight pairs of sneakers
a firefly insect with a glowing tail reading a tiny bedtime storybook
a dragonfly pilot with jewelled goggles
a glass frog with a visible tiny heart
a grumpy toad on a lily throne
a green cricket insect playing a tiny violin
a chameleon failing to match a tartan blanket
a pink orchid mantis pretending to be a flower
an ant carrying a single enormous crumb proudly
a gecko licking its own eye
a worm in a smart top hat emerging from an apple
a newt with a flame-coloured belly
a blue morpho butterfly with a person's calm face in its wing pattern
# dinos | Dinosaurs today | funny cute cool | pixar3d clay kawaii_flat pixel16 gouache crochet comic voxel flat_vector origami
a tyrannosaur struggling to take a selfie
a triceratops with flower garlands on its horns
a stegosaurus with guitar-pick plates and a leather vest
a brachiosaurus in a very long scarf
a velociraptor in a librarian's cardigan
a pterodactyl in pilot goggles
an ankylosaurus in a hard hat
a baby dinosaur still wearing half its egg
a parasaurolophus playing its own head like a trumpet
a spinosaurus with a sail painted like a sunset
a fossil dinosaur skull and skeleton with a toothy smile
a T. rex with knitted arm warmers
a feathered raptor with disco plumage
a pachycephalosaurus with a bump and a plaster
a diplodocus peeking down with leaves in its mouth
a dilophosaurus with ruffled collar and drama
a tiny compsognathus with an enormous backpack
a plesiosaur with snorkel and mask
a dinosaur watching a shooting star with hope
a feathered dinosaur with enormously long claws, proudly showing painted nails
# birds | Birds with attitude | funny cool | photo_studio watercolor linocut popart felt flat_vector impasto papercut bauhaus pixar3d
a pigeon with iridescent neck and a gold chain
a furious robin with a puffed-up chest
an owl who has not slept since Tuesday
a cockatoo with a punk crest mid-scream
a puffin with a beak full of paint brushes
a secretary bird with impossible eyelashes
a shoebill staring into your soul
a duck in a yellow raincoat
a rooster with a rainbow comb
a toucan in a tropical shirt
a goose holding a stolen knife-shaped baguette
an ostrich with its head through a picture frame
a tiny wren with a huge voice
a crow with a collection of shiny buttons
a kingfisher like a blue jewel
a chicken wearing pearls
a heron pretending to be a monk
a cassowary with a warning look
a penguin with yellow eyebrows blowing in the wind
a hummingbird drinking from an espresso cup
# pixelheroes | Pixel party | retro cool cute | pixel16 pixel8 voxel
a knight with a blue plume and a cracked shield
a fire mage with a candle-flame hat
a treasure chest that is definitely a monster
a ninja frog with a red headband
a space marine in chipped orange and white armour with a round green visor
a healer girl with a glowing white staff
a shopkeeper cat with round spectacles
a skeleton guitarist
a pink slime with a crown
a pirate captain with a parrot and a hook
a vampire lord with a flowing red cape
a farmer with a straw hat and a prize turnip
a cyber samurai with a neon blade
a ghost with a bow tie
a mushroom warrior with leaf armour
an elf archer with a silver braid
a robot with a heart on its screen
a grumpy wizard with a purple beard
a dragon hatchling on a pile of coins
a detective with a brown coat and pipe
# craftfolk | Handmade folk | cute cozy | felt crochet clay embroidery papercut ceramic origami plush mosaic
a fox in a tiny tweed waistcoat
a lighthouse keeper with a bushy white beard
a girl with wool-red plaits and a goose
a bear baking bread
a mouse in a matchbox bed
an old fisherman with a yellow coat and a herring
a rabbit violinist in a velvet dress
a hedgehog postman with letters on his spines
a woman with a garden growing in her hair
a sleepy moon with rosy cheeks
a smiling sun with wavy rays
a badger drinking tea in an armchair
a whale carrying a small village
a boy with a red balloon
a frog king on a button throne
a sheep knitting its own jumper
a winter robin on a spade handle
a folk-dancing couple with bright patterned sleeves
an elephant with embroidered flowers on its ears
a tortoise with a patchwork shell
# history | Through the ages | serious elegant funny | oil_master mosaic ukiyoe photo_bw fantasy_paint linocut artnouveau impasto
a Renaissance woman astronomer with a brass astrolabe
a Roman baker with flour on her stola
a Victorian inventor with singed eyebrows
a Heian court poet with long trailing hair
a Viking shipwright with braided blond beard and sawdust
a Baroque gentleman in a ridiculous powdered wig
a Benin bronze-caster with coral beads
a medieval monk who has doodled a snail on his manuscript
a 1920s aviator with a leather cap and scarf
a Mughal court painter holding a single-hair brush
an Art Deco flapper with a beaded headband
a Maya ball player with jade ear ornaments
a Regency lady with a sly smile behind a fan
a Silk Road merchant with kohl-lined eyes
a samurai woman with a naginata and calm brow
a 1960s space-programme mathematician with a cat-eye frame and chalk
an ancient Greek philosopher covering a yawn
a Harlem jazz-age poet in a three-piece suit
a 1970s disco queen with glitter lids
a Stone Age artist with an ochre handprint on her cheek
# surreal | Surreal heads | surreal cool mysterious | photo_studio oil_master psychedelic risograph chrome impasto photo_gel gouache papercut
a person whose head is a slowly opening peony
a man with a birdcage for a head and one canary
a woman whose hair is a breaking ocean wave
a face folded like a letter in an envelope
a person with a tiny thunderstorm for a head
a man with a staircase spiralling out of his hat
a portrait where the face is a window onto a summer meadow
a woman made of stacked teacups
a person peeling an orange that is their own head
a head made of balloons tied with one string
a man with a goldfish swimming behind his glasses
a figure in a suit with a crescent moon for a face
a woman with a city skyline for a crown
a face with keyhole-shaped openings instead of eyes, light shining through
a waiter whose head is a melting clock
a face made from autumn fruit and vegetables
a person with a lighthouse growing from their forehead
a bust with clouds drifting through its hollow head
a woman blowing smoke that turns into swallows
a man whose beard is a waterfall with tiny kayakers
# geo | Minimal and geometric | minimal elegant cool | bauhaus flat_vector lineart papercut risograph linocut lowpoly glass origami
a fox face built from a handful of triangles
an owl made of concentric circles
a serene face in profile with one flowing line
a mountain and sun inside a circle
a koi fish with its body curved into a ring
a cat silhouette with one bright eye
a whale tail and a crescent moon
a stylised eye with a landscape in the iris
a hummingbird of overlapping transparent shapes
a lion's mane as radiating bars
a single monstera leaf with bold shadow
a bear made of two arcs and a dot
a crane in flight, all sharp folds
a wave curling into a spiral
a face split into two contrasting colours
a paper boat on one blue stripe
an abstract rooster from half circles
a wolf howling formed from negative space
a hand holding a tiny star
a snail shell in golden-ratio arcs
# abstract | Abstract and hypnotic | minimal cool surreal | glass chrome psychedelic photo_macro impasto stainedglass mosaic papercut synthwave
a glowing orb filled with swirling ink in water
an iridescent soap bubble with a storm inside
a geode cracked open to violet crystal
a marble with a tiny galaxy trapped in it
a knot of thick rainbow ribbon
a sphere of layered agate rings
a liquid flower of molten gold and blue
a spiral of stacked coloured stones
a glowing ember heart of lava
a ball of tangled neon light tubes
an eye-like vortex of feathers in peacock colours
a frozen splash of pink paint in mid-air
a planet of moss with golden rivers
a kaleidoscope of butterfly wings
a floating cube of rippling sea water
a flame in impossible pastel colours
an opal moon with fire beneath the surface
swirling folds of velvet cloth forming a labyrinth
coloured pencils arranged in a circle like a sunburst
a drop of honey with light caught inside
# tinyworlds | Tiny worlds | cozy fantasy minimal | isometric papercut gouache watercolor voxel storybook_anime glass embroidery synthwave
a whole village inside a snow globe
a lighthouse on a rock the size of a teacup
a treehouse glowing at dusk in one giant tree
a tiny island with one palm and a hammock
a cosy cabin under northern lights
a campfire ring under a galaxy
a steaming ramen stall on a rainy corner
a castle balanced on a floating boulder
a garden growing inside a light bulb
a greenhouse on the moon
a library carved into a hollow stump
a hot-air balloon shaped like a whale
a waterfall pouring out of a teapot
a desert caravan inside a bottle
a tiny train circling a birthday cake
a floating bathtub boat on a pink sea
a windmill in a field of giant tulips
a mountain shrine above a sea of clouds
a submarine peeking through a coral arch
a bakery shaped like a loaf of bread
# music | Scenes and subcultures | cool retro | photo_flash photo_gel graffiti risograph comic popart anime_modern photo_film synthwave
a punk with a tartan mohawk and safety-pin earrings
a goth with elaborate lace makeup and a lollipop
a hip-hop producer with a gold tooth and vintage headphones
a rockabilly woman with victory rolls and a cherry scarf
a metalhead grandfather with a long grey beard and studded vest
a K-pop inspired idol with silver hair and a pearl ear cuff
a folk singer with a wildflower-covered banjo
a raver with kandi bracelets and star-shaped glasses
a ska trumpeter in checkerboard suspenders
a drum majorette mid-twirl
a techno DJ in a black visor
an emo kid with a side-swept fringe and a hidden smile
a mariachi violinist in an embroidered jacket
a breakdancer frozen upside down
an opera diva in horned helmet, loving it
a lo-fi beatmaker with a sleepy cat in her lap
a reggae bassist with long locs and a knitted cap
a cellist with paint-splattered hands
a visual-kei guitarist with blue and black hair
a one-man band with cymbals between the knees
# hobbies | Sports and hobbies | cool funny | anime_modern pixar3d photo_golden flat_vector comic popart gouache clay photo_film
a skateboarder with scraped elbows and a huge smile
a rock climber chalking her hands, focused
a chess prodigy staring over the king
a wild swimmer in a woolly hat and goggles
a cyclist with mud freckles
a birdwatcher with a bird sitting on the binoculars
a pottery maker with clay up to the elbows
a tabletop game master behind a screen, cackling
a roller-derby player with star face paint
a wheelchair basketball player spinning a ball
a surfer grandmother with a bleached braid
a mushroom forager with a brimming basket
a boxer with pink gloves and kind eyes
a knitter tangled completely in yarn
a fencer lifting her mask, hair everywhere
an archer with a feather tucked in his cap
a home baker proudly showing a collapsed cake
a speed-cuber with blurred hands
a stargazer with a telescope and a thermos
a table-tennis champion in a sweatband
# elders | Legendary elders | cool funny serious | photo_golden photo_studio photo_gel pixar3d oil_master popart photo_film anime_modern
a grandmother in heart-shaped sunglasses and a leather jacket
a grandfather with a braided white beard and tattooed knuckles
an old woman with pink hair blowing a bubble-gum bubble
a retired sailor with a parrot and a pipe of soap bubbles
a grandmother gamer in a glowing headset, winning
an elderly man in a sharp lavender suit with a cane
a great-grandmother with a falcon on her glove
an old beekeeper with a beard of flowers
a silver-locked yoga teacher, serene and slightly smug
a grandfather in a hand-knitted space jumper
an elderly woman DJ with stacked bangles
an old man laughing so hard his glasses slip
a weathered mountain guide with ice in his eyebrows
a grandmother motorcyclist with goggle tan lines
an elegant old dancer with a silver chignon
a grandfather with a kitten asleep in his hat
a wise herbalist with deep wrinkles and bright eyes
an old magician pulling out the wrong animal
a grandmother with a sleeve of rose tattoos
an elderly couple in matching tracksuits
# weather | Weather and elements | cute cool fantasy | anime_modern kawaii_flat glass fantasy_paint papercut pixar3d watercolor ukiyoe anime_pastel
a small raincloud having a little cry
a dark thundercloud with a face and wild hair, drumming with lightning-bolt sticks
a snow spirit with frost-fern freckles
a heatwave lady with shimmering edges
a rainbow with a tired face and loosened tie
a small boy whose head is a candle flame, trying not to flicker
a wind spirit with kites tangled in her hair
a puddle with a reflected smile
a fog gentleman buttoned into a grey coat
an autumn spirit with a scarf of turning leaves
a volcano with a nervous smile
a moonbeam girl with translucent sleeves
a big ocean wave with a smug face, its foam styled like perfect hair
a round icy hailstone with a smile, wearing a helmet
a dancer made of shimmering sand rising from desert dunes
a campfire spark with big dreams
an aurora fox trailing green light
a snowy mountain peak with a face, wearing a cloud as a scarf
a spring breeze spirit with pollen freckles
a comet with a child's face and a blazing tail like a ponytail
# moods | Whole mood | funny cute | sticker pixar3d photo_flash comic kawaii_flat popart clay anime_90s photo_studio
a frog sitting very still and accepting everything
a cat with wide eyes holding a cup of coffee with both paws
a person buried in a duvet with only the eyes showing
a raccoon caught in fridge light
an opossum screaming cheerfully
a ghost who has simply given up
a woman laughing while everything behind her is gently on fire
a hamster in a business suit, overwhelmed
a pigeon walking away from an explosion
a man with cucumber slices on his eyes and zero regrets
a llama with a fringe covering its eyes, chewing
a sloth giving a slow thumbs up
a goat with its tongue out
a person with a paper bag on their head and a drawn smile
a bear waking up in the wrong month
a seal clapping for itself
a chicken striking an extremely confident pose
a potato with arms crossed
a panda lying face-up among deadlines
a fox squinting with deep suspicion
# seasons | Holidays and seasons | cute cozy funny | pixar3d gouache felt papercut kawaii_3d clay watercolor storybook_anime crochet
a snowman with a carrot nose and a hot cocoa
a reindeer with fairy lights tangled in its antlers
a pumpkin with a cosy scarf
a ghost trick-or-treating under a floral sheet
a gingerbread architect with icing plans
a bunny painting eggs with a moustache of paint
a lucky red-and-gold lion dancer
a black cat in a sparkly New Year hat
a turkey in disguise as a pineapple
a girl with a paper lantern at a summer festival
an exploding firework with a delighted face in the middle
a bat in a tiny witch hat
a polar bear with ice skates around its neck
an elf asleep on a pile of ribbon
a maple-leaf fox in tall grass
a diya lamp glowing with a gentle face
a beach crab with a cocktail umbrella
a balloon-animal dog twisted from a heart-shaped pink balloon
a penguin caroler with a song sheet
a spring lamb in a raincoat of petals
# steampunk | Brass and steam | cool retro fantasy | oil_master fantasy_paint comic photo_studio lowpoly artnouveau anime_modern linocut clay
an airship captain with a brass jaw and feathered tricorn
a clockmaker with a tiny door in her forehead
an owl made of copper gears
a lady explorer with a steam-powered prosthetic arm
a teapot automaton with a porcelain face
a mad chemist with green-stained fingers and wild hair
a mechanical beetle the size of a hat
a steam-train driver with soot freckles
a gentleman with a telescoping monocle
a clockwork ballerina with a wind-up key
a submarine engineer in a riveted helmet
a brass octopus wearing a bowler
a street inventor girl with a jetpack made from kettles
a mechanical heart surgeon with magnifying goggles
a fox in goggles riding a small brass airship
a copper phoenix venting steam
a postman with spring-loaded boots
a tattooed gear-smith with a leather apron
a pocket-watch spirit with roman numeral freckles
a rat tinkerer in a thimble helmet
"""

COLLECTIONS = []  # (id, label, [vibes], [style keys], [subjects])
for block in TEXT.strip().split("\n# "):
    head, *lines = block.lstrip("# ").splitlines()
    cid, label, vibes, styles = (x.strip() for x in head.split("|"))
    COLLECTIONS.append((cid, label, vibes.split(), styles.split(), [x.strip() for x in lines if x.strip()]))
