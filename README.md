# ascii-watch

A mechanical watch made of nothing but letters: the word "time" in 26 languages. It winds up, assembles itself, ticks, and tells your real time.

https://github.com/user-attachments/assets/6005c4e0-6441-41ee-8479-855b43a46c38

Turn the sound on: it ticks, and in slow motion you can hear each part of a tick.

It has 92 separate parts and about 60,000 letters. Every gear tooth is one letter.

## Run it

On Windows, download the repository and double-click `Watch.bat`. It needs Python 3; the first run installs four small packages. Anywhere else:

```
pip install -r requirements.txt
python watch.py
```

| Key | What it does |
|---|---|
| `W A S D`, `Q E` | Fly around; hold `Shift` to fly faster |
| Drag / scroll | Turn / zoom |
| `Space` | Take it apart / put it back |
| `B` | See the back / the front |
| `T` | Slow motion |
| `←` `→` | Run it slower / faster, up to 400 times |
| `↑` `↓` | Volume |
| `C` | Wind it |
| `X` | See through everything |
| `H` / `R` | Back to the first view / start again |
| `M` / `Tab` | Mute / hide the list of controls |

## It really is a watch

- **The gears are right.** The wheels follow a classic hand-wound layout: 80 teeth drive 10, 60 drive 8, 70 drive 7, then a 15-tooth escape wheel. That makes exactly five ticks a second.
- **The escapement works.** The balance knocks the fork, the fork frees one tooth, and the next tooth lands on the other stone.
- **Winding does something.** The crown turns the ratchet, the click drops behind each tooth, and the mainspring tightens from the wall of the barrel to its centre.
- **The hands are set through the crown**, by the same small gears a real watch uses. After that they follow your computer's clock.
- **The sound is made, not recorded.** A tick is three tiny sounds a few thousandths of a second apart. Slow motion pulls them apart so you can hear each one.

`movement.py` is the design, drawn in millimetres. `watch.py` runs it, `sound.py` makes the noise. After changing the design, run `python movement.py` (it also needs `shapely`).

## How it evolved

It began as a companion to two flowers, [ascii-flower](https://github.com/ThribhuwanR/ascii-flower) and [ascii-bloom](https://github.com/ThribhuwanR/ascii-bloom). Each version is one commit, so you can open or run any of them.

**1. A watch, more or less.** [code](https://github.com/ThribhuwanR/ascii-watch/tree/7ff3697)
Five wheels, a balance, and the real time. It looked good, but it was half-baked: five wheels are not a movement.

<img src="history/images/watch1.jpg" alt="Version 1" width="440">

**2. A complete movement.** [code](https://github.com/ThribhuwanR/ascii-watch/tree/114d247)
Redesigned from how real movements are built: mainspring, gear train, escapement, balance, winding and setting parts, bridges, jewels and screws. Gold took the lead, and letters started turning on all three axes to sit on whatever they cover.

<img src="history/images/watch2.jpg" alt="Version 2, front" width="410"> <img src="history/images/back2.jpg" alt="Version 2, back" width="410">

**3. Fly through it.** [code](https://github.com/ThribhuwanR/ascii-watch/tree/89e8fea)
You could only turn it from outside, and up close the small shafts looked like black plugs. Now you can fly anywhere, and the round parts are open, so you see their far side through the gaps.

![Version 3, flying between the wheels](history/images/fly3.jpg)

**4. Two colours instead of six.** [code](https://github.com/ThribhuwanR/ascii-watch/tree/8636566)
Blue, red, white and bright gold were all fighting each other. It came down to burnt gold and warm ivory. The numerals became slim markers, and the plate moved into the background.

<img src="history/images/watch4.jpg" alt="Version 4, front" width="410"> <img src="history/images/back4.jpg" alt="Version 4, back" width="410">

**5. Half as thick.** [code](https://github.com/ThribhuwanR/ascii-watch/tree/c36538c)
From the side it was a tin can, about 11 mm thick. Every layer of the movement got thinner and the case now curves in towards the wrist: about 5 mm.

<img src="history/images/side4.jpg" alt="Before: 11 mm" width="410"> <img src="history/images/side5.jpg" alt="After: 5 mm" width="410">

**6. It comes alive.** [code](https://github.com/ThribhuwanR/ascii-watch/tree/f38a923)
It now opens with five seconds of winding, and has the sounds of a real movement. The controls are on screen, because nobody could remember them.

![Version 6, being wound](history/images/winding6.jpg)

**7. Your speed, your volume.** [code](https://github.com/ThribhuwanR/ascii-watch/tree/56eaed1)
It was far too loud, and after slow motion it raced to catch up. The sound is now quiet by default. The watch runs from an eighteenth of real speed to 400 times faster, and afterwards sets its own hands through the crown instead of rushing. This is the current version.

## Credit

The idea of a watch assembling itself from letters comes from [a reel by formflux.dev](https://www.instagram.com/reel/DhYUXqHI1-b/). The design and the code here are original, made with help from Claude. Tooth counts follow published measurements of the ETA/Unitas 6498, and the gold look was inspired by the F.P. Journe calibre 1304. The letters are drawn from JetBrains Mono and Noto Sans, both under the Open Font License.
