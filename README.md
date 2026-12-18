# Body Playground

Your webcam turns you into a little 3D figure in a physics playground. Swing your arms to knock over pins, golf, kick things around, and drop in your own stuff. No controller needed: it tracks your whole body.

![Start screen](art/start_screen.png)

### ▶ [Play it now: dejey.github.io/Body-Playground](https://dejey.github.io/Body-Playground/)

Open the link, allow your camera, and stand back so it can see your whole body. No download needed.

## Play

The game is one file, `index.html`. Browsers only let a page use the camera over `http://localhost` or `https`, so open it through a local server instead of double-clicking it:

```
python -m http.server 8123 --bind 127.0.0.1
```

Then go to <http://localhost:8123> and allow the camera. Stand back so your whole body is in the shot. (On Windows, `serve.pyw` does the same thing without a console window.)

It needs internet: three.js, cannon-es, MediaPipe and PeerJS load from CDNs.

## Keys

| Key | What it does |
| --- | --- |
| K | Avatar: pick a character (Billy, Boney, Bob, Bingo), hair (long hair and ponytails swing), clothes (tops incl. suits and tuxedos, bottoms, shoes, scarves, gloves, necklaces), hats, colours |
| M | Switch map |
| I | Insert things: balls, crates, balloons, signs, your own pictures |
| 1–8 | Drop an item; Ctrl+Z undoes |
| C | Clear everything you dropped in (your couch stays) |
| U | Your character's weapon: Billy's foam blaster, Boney's pumpkin cannon, Bob's ray gun, Bingo's flintlock (U again puts it away). Finger-gun with your right hand, or Space, to shoot |
| B | Edit mode: everything freezes; drag things to move them, scroll to lift, R to turn, P to pin it in place (even in mid-air), Delete to remove |
| V | Voice: your avatar's mouth moves when you talk, and you can play with friends |
| Y | Settings: finger-gun and pinch-to-turn on/off, pinch sensitivity, jointed fingers on your avatar, old stretched-torso body, no-jitter hold, face expressions, skeleton preview, shadows, resolution |
| T | Talk on or off |
| F | Facecam: the camera on your avatar's face |
| G | First person: see out of your avatar's eyes. Pinch thumb and index finger on your right hand to look right, left hand to look left, both to look forward (arrow keys work too) |
| P | Face paint: draw on your avatar's face (friends in your room see it) |
| E / Shift+1–6 | Switch between the faces you've drawn (Normal, Happy, Sad, Angry, Wow, Silly) |
| H | Hide the buttons |
| L | Hide or show the tracking skeleton in the corner |
| W | Walk mode |
| Esc | Close panels |

## Streaming

Use the **Stream** button to put a green or clear background behind your avatar and pick a camera: the whole room, one that follows you, a webcam-style close-up, or a facecam that frames just your avatar's face (also the F key). In OBS, either capture the window and add a Chroma Key filter, or paste the **OBS link** from the Stream panel into a Browser source. OBS Virtual Camera then lets you use the avatar as your webcam in Discord or Zoom.

## Playing together

Under **Voice**, one person creates a room and shares its 5-letter code, and up to 4 players join. You see each other's avatars and hear each other. Connections are peer to peer through the free PeerJS server, so players in a room can see each other's IP addresses. Only play with people you know. Each player's physics and inserted items stay on their own screen.

## Testing

Open `index.html?selftest` and check the console for `SELFTEST OK`. It drives the whole tracking pipeline with a made-up body, so it needs no camera.

## Built with

[three.js](https://threejs.org), [cannon-es](https://github.com/pmndrs/cannon-es), [MediaPipe Pose](https://developers.google.com/mediapipe), and [PeerJS](https://peerjs.com).
