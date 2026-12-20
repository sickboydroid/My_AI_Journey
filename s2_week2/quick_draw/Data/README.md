# Quick, Draw! (64 × 64)

This dataset contains 3,450,000 drawings across 345 categories (14.13 GB). Each image is rendered directly from Google's [simplified binary stroke dataset](https://github.com/googlecreativelab/quickdraw-dataset#binary-files-bin), with centered, padded antialiased strokes.

## Data format

- Each `.npy` file contains 10,000 drawings for one category.
- Array shape: `(number_of_drawings, 4096)`.
- Each row is a flattened 64 × 64 grayscale image in row-major order.
- Dtype: `uint8`, with 0 for black background and 255 for white strokes.
- Class labels are assigned alphabetically by filename. There is no predefined train/test split.

| ID | Category | Drawings |
| ---: | --- | ---: |
| 0 | The Eiffel Tower | 10,000 |
| 1 | The Great Wall of China | 10,000 |
| 2 | The Mona Lisa | 10,000 |
| 3 | aircraft carrier | 10,000 |
| 4 | airplane | 10,000 |
| 5 | alarm clock | 10,000 |
| 6 | ambulance | 10,000 |
| 7 | angel | 10,000 |
| 8 | animal migration | 10,000 |
| 9 | ant | 10,000 |
| 10 | anvil | 10,000 |
| 11 | apple | 10,000 |
| 12 | arm | 10,000 |
| 13 | asparagus | 10,000 |
| 14 | axe | 10,000 |
| 15 | backpack | 10,000 |
| 16 | banana | 10,000 |
| 17 | bandage | 10,000 |
| 18 | barn | 10,000 |
| 19 | baseball bat | 10,000 |
| 20 | baseball | 10,000 |
| 21 | basket | 10,000 |
| 22 | basketball | 10,000 |
| 23 | bat | 10,000 |
| 24 | bathtub | 10,000 |
| 25 | beach | 10,000 |
| 26 | bear | 10,000 |
| 27 | beard | 10,000 |
| 28 | bed | 10,000 |
| 29 | bee | 10,000 |
| 30 | belt | 10,000 |
| 31 | bench | 10,000 |
| 32 | bicycle | 10,000 |
| 33 | binoculars | 10,000 |
| 34 | bird | 10,000 |
| 35 | birthday cake | 10,000 |
| 36 | blackberry | 10,000 |
| 37 | blueberry | 10,000 |
| 38 | book | 10,000 |
| 39 | boomerang | 10,000 |
| 40 | bottlecap | 10,000 |
| 41 | bowtie | 10,000 |
| 42 | bracelet | 10,000 |
| 43 | brain | 10,000 |
| 44 | bread | 10,000 |
| 45 | bridge | 10,000 |
| 46 | broccoli | 10,000 |
| 47 | broom | 10,000 |
| 48 | bucket | 10,000 |
| 49 | bulldozer | 10,000 |
| 50 | bus | 10,000 |
| 51 | bush | 10,000 |
| 52 | butterfly | 10,000 |
| 53 | cactus | 10,000 |
| 54 | cake | 10,000 |
| 55 | calculator | 10,000 |
| 56 | calendar | 10,000 |
| 57 | camel | 10,000 |
| 58 | camera | 10,000 |
| 59 | camouflage | 10,000 |
| 60 | campfire | 10,000 |
| 61 | candle | 10,000 |
| 62 | cannon | 10,000 |
| 63 | canoe | 10,000 |
| 64 | car | 10,000 |
| 65 | carrot | 10,000 |
| 66 | castle | 10,000 |
| 67 | cat | 10,000 |
| 68 | ceiling fan | 10,000 |
| 69 | cell phone | 10,000 |
| 70 | cello | 10,000 |
| 71 | chair | 10,000 |
| 72 | chandelier | 10,000 |
| 73 | church | 10,000 |
| 74 | circle | 10,000 |
| 75 | clarinet | 10,000 |
| 76 | clock | 10,000 |
| 77 | cloud | 10,000 |
| 78 | coffee cup | 10,000 |
| 79 | compass | 10,000 |
| 80 | computer | 10,000 |
| 81 | cookie | 10,000 |
| 82 | cooler | 10,000 |
| 83 | couch | 10,000 |
| 84 | cow | 10,000 |
| 85 | crab | 10,000 |
| 86 | crayon | 10,000 |
| 87 | crocodile | 10,000 |
| 88 | crown | 10,000 |
| 89 | cruise ship | 10,000 |
| 90 | cup | 10,000 |
| 91 | diamond | 10,000 |
| 92 | dishwasher | 10,000 |
| 93 | diving board | 10,000 |
| 94 | dog | 10,000 |
| 95 | dolphin | 10,000 |
| 96 | donut | 10,000 |
| 97 | door | 10,000 |
| 98 | dragon | 10,000 |
| 99 | dresser | 10,000 |
| 100 | drill | 10,000 |
| 101 | drums | 10,000 |
| 102 | duck | 10,000 |
| 103 | dumbbell | 10,000 |
| 104 | ear | 10,000 |
| 105 | elbow | 10,000 |
| 106 | elephant | 10,000 |
| 107 | envelope | 10,000 |
| 108 | eraser | 10,000 |
| 109 | eye | 10,000 |
| 110 | eyeglasses | 10,000 |
| 111 | face | 10,000 |
| 112 | fan | 10,000 |
| 113 | feather | 10,000 |
| 114 | fence | 10,000 |
| 115 | finger | 10,000 |
| 116 | fire hydrant | 10,000 |
| 117 | fireplace | 10,000 |
| 118 | firetruck | 10,000 |
| 119 | fish | 10,000 |
| 120 | flamingo | 10,000 |
| 121 | flashlight | 10,000 |
| 122 | flip flops | 10,000 |
| 123 | floor lamp | 10,000 |
| 124 | flower | 10,000 |
| 125 | flying saucer | 10,000 |
| 126 | foot | 10,000 |
| 127 | fork | 10,000 |
| 128 | frog | 10,000 |
| 129 | frying pan | 10,000 |
| 130 | garden hose | 10,000 |
| 131 | garden | 10,000 |
| 132 | giraffe | 10,000 |
| 133 | goatee | 10,000 |
| 134 | golf club | 10,000 |
| 135 | grapes | 10,000 |
| 136 | grass | 10,000 |
| 137 | guitar | 10,000 |
| 138 | hamburger | 10,000 |
| 139 | hammer | 10,000 |
| 140 | hand | 10,000 |
| 141 | harp | 10,000 |
| 142 | hat | 10,000 |
| 143 | headphones | 10,000 |
| 144 | hedgehog | 10,000 |
| 145 | helicopter | 10,000 |
| 146 | helmet | 10,000 |
| 147 | hexagon | 10,000 |
| 148 | hockey puck | 10,000 |
| 149 | hockey stick | 10,000 |
| 150 | horse | 10,000 |
| 151 | hospital | 10,000 |
| 152 | hot air balloon | 10,000 |
| 153 | hot dog | 10,000 |
| 154 | hot tub | 10,000 |
| 155 | hourglass | 10,000 |
| 156 | house plant | 10,000 |
| 157 | house | 10,000 |
| 158 | hurricane | 10,000 |
| 159 | ice cream | 10,000 |
| 160 | jacket | 10,000 |
| 161 | jail | 10,000 |
| 162 | kangaroo | 10,000 |
| 163 | key | 10,000 |
| 164 | keyboard | 10,000 |
| 165 | knee | 10,000 |
| 166 | knife | 10,000 |
| 167 | ladder | 10,000 |
| 168 | lantern | 10,000 |
| 169 | laptop | 10,000 |
| 170 | leaf | 10,000 |
| 171 | leg | 10,000 |
| 172 | light bulb | 10,000 |
| 173 | lighter | 10,000 |
| 174 | lighthouse | 10,000 |
| 175 | lightning | 10,000 |
| 176 | line | 10,000 |
| 177 | lion | 10,000 |
| 178 | lipstick | 10,000 |
| 179 | lobster | 10,000 |
| 180 | lollipop | 10,000 |
| 181 | mailbox | 10,000 |
| 182 | map | 10,000 |
| 183 | marker | 10,000 |
| 184 | matches | 10,000 |
| 185 | megaphone | 10,000 |
| 186 | mermaid | 10,000 |
| 187 | microphone | 10,000 |
| 188 | microwave | 10,000 |
| 189 | monkey | 10,000 |
| 190 | moon | 10,000 |
| 191 | mosquito | 10,000 |
| 192 | motorbike | 10,000 |
| 193 | mountain | 10,000 |
| 194 | mouse | 10,000 |
| 195 | moustache | 10,000 |
| 196 | mouth | 10,000 |
| 197 | mug | 10,000 |
| 198 | mushroom | 10,000 |
| 199 | nail | 10,000 |
| 200 | necklace | 10,000 |
| 201 | nose | 10,000 |
| 202 | ocean | 10,000 |
| 203 | octagon | 10,000 |
| 204 | octopus | 10,000 |
| 205 | onion | 10,000 |
| 206 | oven | 10,000 |
| 207 | owl | 10,000 |
| 208 | paint can | 10,000 |
| 209 | paintbrush | 10,000 |
| 210 | palm tree | 10,000 |
| 211 | panda | 10,000 |
| 212 | pants | 10,000 |
| 213 | paper clip | 10,000 |
| 214 | parachute | 10,000 |
| 215 | parrot | 10,000 |
| 216 | passport | 10,000 |
| 217 | peanut | 10,000 |
| 218 | pear | 10,000 |
| 219 | peas | 10,000 |
| 220 | pencil | 10,000 |
| 221 | penguin | 10,000 |
| 222 | piano | 10,000 |
| 223 | pickup truck | 10,000 |
| 224 | picture frame | 10,000 |
| 225 | pig | 10,000 |
| 226 | pillow | 10,000 |
| 227 | pineapple | 10,000 |
| 228 | pizza | 10,000 |
| 229 | pliers | 10,000 |
| 230 | police car | 10,000 |
| 231 | pond | 10,000 |
| 232 | pool | 10,000 |
| 233 | popsicle | 10,000 |
| 234 | postcard | 10,000 |
| 235 | potato | 10,000 |
| 236 | power outlet | 10,000 |
| 237 | purse | 10,000 |
| 238 | rabbit | 10,000 |
| 239 | raccoon | 10,000 |
| 240 | radio | 10,000 |
| 241 | rain | 10,000 |
| 242 | rainbow | 10,000 |
| 243 | rake | 10,000 |
| 244 | remote control | 10,000 |
| 245 | rhinoceros | 10,000 |
| 246 | rifle | 10,000 |
| 247 | river | 10,000 |
| 248 | roller coaster | 10,000 |
| 249 | rollerskates | 10,000 |
| 250 | sailboat | 10,000 |
| 251 | sandwich | 10,000 |
| 252 | saw | 10,000 |
| 253 | saxophone | 10,000 |
| 254 | school bus | 10,000 |
| 255 | scissors | 10,000 |
| 256 | scorpion | 10,000 |
| 257 | screwdriver | 10,000 |
| 258 | sea turtle | 10,000 |
| 259 | see saw | 10,000 |
| 260 | shark | 10,000 |
| 261 | sheep | 10,000 |
| 262 | shoe | 10,000 |
| 263 | shorts | 10,000 |
| 264 | shovel | 10,000 |
| 265 | sink | 10,000 |
| 266 | skateboard | 10,000 |
| 267 | skull | 10,000 |
| 268 | skyscraper | 10,000 |
| 269 | sleeping bag | 10,000 |
| 270 | smiley face | 10,000 |
| 271 | snail | 10,000 |
| 272 | snake | 10,000 |
| 273 | snorkel | 10,000 |
| 274 | snowflake | 10,000 |
| 275 | snowman | 10,000 |
| 276 | soccer ball | 10,000 |
| 277 | sock | 10,000 |
| 278 | speedboat | 10,000 |
| 279 | spider | 10,000 |
| 280 | spoon | 10,000 |
| 281 | spreadsheet | 10,000 |
| 282 | square | 10,000 |
| 283 | squiggle | 10,000 |
| 284 | squirrel | 10,000 |
| 285 | stairs | 10,000 |
| 286 | star | 10,000 |
| 287 | steak | 10,000 |
| 288 | stereo | 10,000 |
| 289 | stethoscope | 10,000 |
| 290 | stitches | 10,000 |
| 291 | stop sign | 10,000 |
| 292 | stove | 10,000 |
| 293 | strawberry | 10,000 |
| 294 | streetlight | 10,000 |
| 295 | string bean | 10,000 |
| 296 | submarine | 10,000 |
| 297 | suitcase | 10,000 |
| 298 | sun | 10,000 |
| 299 | swan | 10,000 |
| 300 | sweater | 10,000 |
| 301 | swing set | 10,000 |
| 302 | sword | 10,000 |
| 303 | syringe | 10,000 |
| 304 | t-shirt | 10,000 |
| 305 | table | 10,000 |
| 306 | teapot | 10,000 |
| 307 | teddy-bear | 10,000 |
| 308 | telephone | 10,000 |
| 309 | television | 10,000 |
| 310 | tennis racquet | 10,000 |
| 311 | tent | 10,000 |
| 312 | tiger | 10,000 |
| 313 | toaster | 10,000 |
| 314 | toe | 10,000 |
| 315 | toilet | 10,000 |
| 316 | tooth | 10,000 |
| 317 | toothbrush | 10,000 |
| 318 | toothpaste | 10,000 |
| 319 | tornado | 10,000 |
| 320 | tractor | 10,000 |
| 321 | traffic light | 10,000 |
| 322 | train | 10,000 |
| 323 | tree | 10,000 |
| 324 | triangle | 10,000 |
| 325 | trombone | 10,000 |
| 326 | truck | 10,000 |
| 327 | trumpet | 10,000 |
| 328 | umbrella | 10,000 |
| 329 | underwear | 10,000 |
| 330 | van | 10,000 |
| 331 | vase | 10,000 |
| 332 | violin | 10,000 |
| 333 | washing machine | 10,000 |
| 334 | watermelon | 10,000 |
| 335 | waterslide | 10,000 |
| 336 | whale | 10,000 |
| 337 | wheel | 10,000 |
| 338 | windmill | 10,000 |
| 339 | wine bottle | 10,000 |
| 340 | wine glass | 10,000 |
| 341 | wristwatch | 10,000 |
| 342 | yoga | 10,000 |
| 343 | zebra | 10,000 |
| 344 | zigzag | 10,000 |
| | **Total** | **3,450,000** |

## Loading and displaying a drawing

From the `quick_draw` project directory:

```python
import numpy as np
import matplotlib.pyplot as plt

cats = np.load('Data/cat.npy', mmap_mode='r')
plt.imshow(cats[0].reshape(64, 64), cmap='gray_r', vmin=0, vmax=255)
plt.axis('off')
plt.show()
```

## Loading a balanced training subset

The project's `data_loader.py` uses memory-mapped files, samples rows without replacement and writes directly into one shuffled output array.

```python
from data_loader import load_data

X, y, mapping = load_data(300, dtype=np.float16)
print(X.shape)  # (103500, 4096)
print(y.shape)  # (103500,)
```

`X` is normalized to [0, 1], `y` contains integer class IDs, and `mapping` lists the class names in label order. With 300 drawings per class, `X` uses about 0.85 GB with `float16`, or 1.70 GB with `float32`. Increase the sample count once sufficient RAM is available.

Use `X.shape[1]` as the dense model input dimension and `len(mapping)` as the number of output classes. The alphabetical label order changed when the dataset expanded from 10 to 30 classes. For an older model trained on the 10-class dataset, the original mapping was airplane, bicycle, butterfly, cat, elephant, fish, guitar, house, octopus, pizza. Always save the label mapping alongside a trained model.
