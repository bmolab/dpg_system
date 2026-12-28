"""OSC transport, messages, widgets, query, and the pipo sensors."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build
from help_common import SIG, PLOT, INT, FLT, starter

# ----------------------------------------------------------------- osc_source
body = """These are the connections: the sockets OSC arrives on and leaves by.

OSC is how this patch talks to other machines and other software - a lighting 
desk, a sound console, a phone, another instance of this system. A message is 
an ADDRESS, which looks like a file path, and some values.

THE NODES:

osc_source        listen on a port
osc_source_async  the same, on its own thread
osc_target        send to an address and port
osc_device        a source and a target together, for something you both send 
                  to and hear from
osc_manager       the registry: what sources and targets exist

SOURCES AND TARGETS ARE NAMED:
You create a source or a target once, give it a name, and everything else in 
the patch refers to it by that name rather than by address and port. 
osc_receive and osc_send take a 'source name' or 'target name' - so moving a 
console to a different IP means changing one node, not twenty.

osc_device IS THE COMMON CASE:
Most things you talk to also talk back. A device is one node holding both 
directions, with the target port and the source port separate because they 
usually differ.

CHOOSING A SOURCE TYPE:
osc_source is the plain one. osc_source_async runs its own event loop, which 
matters when messages arrive faster than the patch's frame rate - a motion 
source at 200 Hz will otherwise be handled in bursts.

Both have a 'handle in main loop' or 'use_queue' option, and this is the 
setting to know about. An OSC message arriving on a network thread can trigger 
nodes on that thread, which is unsafe for anything doing GL work or touching 
widgets. Queueing hands them to the main loop instead. If a patch crashes or 
behaves strangely only when OSC is flowing, turn this on.

SYNTAX:
osc_source <name> <port>
osc_target <name> <ip> <port>
osc_device <name> <ip> <target port> <source port>

EXAMPLE:
osc_target console 192.168.1.50 8000

INPUTS and PARAMETERS:

name:
What this connection is called. Everything else refers to it by this.

ip:
The address to send to (osc_target, osc_device).

port:
On osc_target, the port to send to; on osc_source and osc_source_async, the port to listen on.

target port:
The port osc_device sends to.

source port:
The port osc_device listens on.

osc to send:
Messages out.

use_queue:
Hand incoming messages to the main loop rather than acting on the network thread. Off by default; tick it if OSC drives anything that draws or touches widgets.

handle in main loop:
Hand incoming messages to the main loop rather than acting on the network thread. On by default; leave it on if OSC drives anything that draws or touches widgets.

sources (osc_manager):
The registry of what exists.

OUTPUTS: 

osc received:
Everything arriving on this connection, address and all.

RELATED:
osc_receive filters that stream down to one address. 
osc_send is the tidier way to send to a named target."""

demo = [
    {'key': 'tg', 'init': 'osc_target console 127.0.0.1 8000', 'pos': (30, 62),
     'w': 280, 'h': 220},
    {'key': 'c0', 'comment': True, 'text': 'named once; everything else refers to\nit by name, not by address',
     'pos': (30, 300)},
    {'key': 'sr', 'init': 'osc_source listener 8001', 'pos': (30, 375), 'w': 280, 'h': 220},
    {'key': 'c2', 'comment': True, 'text': 'tick use_queue if OSC drives anything\nthat draws or touches widgets',
     'pos': (30, 610)},
    {'key': 'pr', 'init': 'print osc', 'pos': (30, 685), 'w': 180, 'h': 120,
     'props': {'identifier': 'osc', 'precision': 3}},
    {'key': 'om', 'init': 'osc_manager', 'pos': (350, 375), 'w': 260, 'h': 200},
    {'key': 'c4', 'comment': True, 'text': 'what sources and targets exist',
     'pos': (350, 590)},
]
links = [('sr', 'osc received', 'pr', 'in')]
print(build('osc_source', 'osc_source and osc_target - the connections', body, demo,
            links, demo_width=630, text_width=800, text_height=720))

# ---------------------------------------------------------------- osc_receive
body = """These send and receive individual messages, by address.

An OSC address looks like a file path - /fader/1/level, /body/left_hand/x. 
A connection carries all of them mixed together; these three pick out the ones 
you want and send the ones you mean.

THE NODES:

osc_receive  everything arriving at one address
osc_send     send to one address on a named target
osc_route    split an incoming stream by address, one outlet each

osc_route IS THE USEFUL ONE:
Give it a list of addresses and it grows an outlet for each, sending each 
message out of its own. Anything that matches nothing goes to 'unmatched' - 
and wiring that up is worth doing, because it is how you discover what a device 
is actually sending as opposed to what its documentation says.

That is the normal way to handle a device: one source, one route, and a branch 
per thing you care about. The alternative - an osc_receive per address - works 
but scales badly and hides the shape of what is arriving.

THROTTLING:
osc_receive has a 'throttle (ms)' setting, which limits how often it passes a 
message on. Some devices send continuously at a rate far beyond what anything 
downstream needs; throttling there is cheaper than filtering afterwards, and it 
keeps the patch's frame from being spent on messages it will discard.

SYNTAX:
osc_receive <source name> <address>
osc_send <target name> <address>
osc_route <address> <address> ...

EXAMPLE:
osc_route /fader /button /encoder

INPUTS and PARAMETERS:

source name:
On osc_receive: which incoming connection to listen on - the name you gave an osc_source or osc_device.

target name:
On osc_send: which outgoing connection to send through - the name you gave an osc_target or osc_device.

address:
The OSC address. On osc_receive this is what to listen for; on osc_send it is 
where to send.

in (osc_route):
The stream to split - patch it from a source's 'osc received'.

throttle (ms) (osc_receive):
Minimum time between messages passed on.

type (osc_send):
How to type the outgoing values.

OUTPUTS: 

osc received:
Messages at that address.

one outlet per address (osc_route):
The matching messages.

unmatched:
Everything that matched nothing. Wire it up.

A NOTE ON ADDRESS MATCHING:
OSC addresses are hierarchical, and routing on a prefix catches everything 
below it - /fader catches /fader/1/level. That is usually what you want, and 
it means the order you list addresses in matters when one is a prefix of 
another."""

demo = [
    {'key': 'sr', 'init': 'osc_source listener 8001', 'pos': (30, 62), 'w': 280, 'h': 220},
    {'key': 'rt', 'init': 'osc_route /fader /button', 'pos': (30, 305), 'w': 280, 'h': 160},
    {'key': 'c0', 'comment': True, 'text': 'one outlet per address', 'pos': (30, 480)},
    {'key': 'f1', 'init': 'float', 'pos': (30, 520), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'i1', 'init': 'int', 'pos': (180, 520), 'w': 127, 'h': 42, 'props': INT},
    {'key': 'pr', 'init': 'print unmatched', 'pos': (30, 585), 'w': 200, 'h': 120,
     'props': {'identifier': 'unmatched', 'precision': 3}},
    {'key': 'c1', 'comment': True, 'text': 'wire unmatched up: it tells you what\nthe device is really sending',
     'pos': (30, 720)},
    {'key': 'sl', 'init': 'slider 0.0', 'pos': (350, 305), 'w': 220, 'h': 60,
     'props': {'min': 0.0, 'max': 1.0, 'format': '%.2f', 'width': 200}},
    {'key': 'sn', 'init': 'osc_send console /fader/1', 'pos': (350, 380), 'w': 280, 'h': 180},
    {'key': 'c3', 'comment': True, 'text': 'and out to a named target', 'pos': (350, 575)},
]
links = [('sr', 'osc received', 'rt', 'in'),
         ('rt', 'unmatched', 'pr', 'in'),
         ('sl', 'float out', 'sn', 'osc to send')]
print(build('osc_receive', 'osc_receive, osc_send, osc_route - by address', body,
            demo, links, demo_width=660, text_width=800, text_height=720))

# ------------------------------------------------------------------ osc_float
body = """These are ordinary widgets that send and receive OSC by themselves.

A slider wired to an osc_send does the same job. What these save is the wiring, 
and what they add is the two-way behaviour: the widget both sends when you move 
it AND moves when a message arrives at its address. So the patch and the remote 
surface stay in step without you arranging it.

THE NODES:

osc_float    osc_int     osc_slider   osc_knob
osc_string   osc_message osc_button   osc_toggle
osc_menu     osc_radio   osc_vector

Each behaves like the plain widget of the same name - see the float, slider, 
button and menu help patches for what they do as controls. What follows is 
only what the osc_ prefix adds.

THE TWO SETTINGS THAT MATTER:
'path' is the OSC address this widget lives at. 'target name' is which 
connection it sends on - the name you gave an osc_target or osc_device.

Set those two and the widget is on the network. Nothing else is needed.

WHY TWO-WAY MATTERS:
A control surface that shows the wrong value is worse than none, because 
someone will act on it. If the patch changes a level and the remote fader stays 
where it was, the next touch of that fader jumps the level back. These widgets 
send and receive at the same address, so the surface follows whatever moved it - 
the patch, a person, or another controller.

osc_vector IS FOR THE MULTI-VALUE CASE:
A position, a colour, a set of weights - several numbers under one address. 
'rows' and 'columns' shape it, so a grid of values is one node and one address 
rather than a node each.

THE 'mode' OPTION:
The widgets with a 'mode' option take part in OSCQuery in one of three ways. local (the default) publishes the widget as a parameter of this app. proxy mirrors a parameter on the remote service named in 'target name', at 'address'. peer does that and also takes the updates the service pushes. If a widget does not follow a remote device, check that 'mode', 'target name' and 'address' agree.

SYNTAX:
osc_slider <path>
osc_float <path>

EXAMPLE:
osc_slider /fader/1

INPUTS and PARAMETERS:

path:
The OSC address.

target name:
Which connection to send on.

mode:
How the widget takes part in OSCQuery: local (the default) publishes it as a parameter of this app; proxy mirrors a parameter on the remote service named in 'target name'; peer does that and also takes the updates the service pushes.

address:
The OSC address the widget sends to and listens at. A leading / is added if missing.

rows (osc_vector):
How many rows of values.

columns (osc_vector):
How many values in each row.

OUTPUTS: 

out:
The value, as an ordinary patch message, whether it came from the widget or 
from the network.

RELATED:
The param_ widgets carry a name without the networking. 
osc_send and osc_receive do the same job explicitly when you want the messages 
visible in the patch."""

demo = [
    {'key': 'tg', 'init': 'osc_target console 127.0.0.1 8000', 'pos': (30, 62),
     'w': 280, 'h': 220},
    {'key': 'os', 'init': 'osc_slider /fader/1', 'pos': (30, 305), 'w': 280, 'h': 200},
    {'key': 'c0', 'comment': True, 'text': 'set path and target name; that is all',
     'pos': (30, 520)},
    {'key': 'f1', 'init': 'float', 'pos': (30, 560), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'c1', 'comment': True, 'text': 'it moves when a message arrives too',
     'pos': (30, 610)},
    {'key': 'ot', 'init': 'osc_toggle /mute/1', 'pos': (350, 305), 'w': 280, 'h': 200},
    {'key': 'i1', 'init': 'int', 'pos': (350, 520), 'w': 127, 'h': 42, 'props': INT},
    {'key': 'ov', 'init': 'osc_vector /colour', 'pos': (350, 585), 'w': 280, 'h': 220},
    {'key': 'c2', 'comment': True, 'text': 'several numbers, one address', 'pos': (350, 820)},
]
links = [('os', 'float out', 'f1', ''), ('ot', '', 'i1', '')]
print(build('osc_float', 'osc widgets - controls that are already on the network',
            body, demo, links, demo_width=670, text_width=800, text_height=760))

# ------------------------------------------------------------- osc_query_json
body = """Prints the OSC namespace this patch publishes, as OSCQuery JSON.

THE NODE:

osc_query_json   print this app's own OSC address registry to the console

WHAT IT PRINTS:
Every OSC node you make - osc_device, osc_source, osc_target, osc_receive,
osc_send, osc_cue, the osc widgets, the eos senders - enters its address in a
registry the app keeps, laid out the way OSCQuery describes a namespace: a tree
of addresses, each with its type, and for the widgets a range and current
value. Press the button and this node prints that whole tree, indented and
sorted, to the console the app was launched from.

So it answers "what addresses does this patch expose, and under what names",
which is the question to ask before pointing another program or another
machine at it. Each entry sits under the patcher it lives in and the name of
the device or connection it uses, so two sliders with the same address on
different devices stay apart.

Each node's own 'path' option shows the single path it was given in this tree,
or 'Registration Failed'.

WHAT IT DOES NOT PRINT:
It does not ask a remote device for its description - this is the app's own
side, not the far end's. To read a remote device's namespace use oscq_browse.

Nodes inside a subpatcher that holds an oscq_host are entered in that
service's own registry instead, and do not appear here.

Nothing is printed into the patch: the output goes to the console only.

SYNTAX:
osc_query_json

EXAMPLE:
osc_query_json

INPUTS and PARAMETERS:

print osc query json:
Print the registry.

OUTPUTS:

None - it prints to the console.

RELATED:
oscq_service, oscq_host and oscq_browse, which publish a namespace on the
network and read other devices' namespaces.
osc_cue, which used to share this page."""

demo = [
    {'key': 'dv', 'init': 'osc_device console 127.0.0.1 8000 8001', 'pos': (30, 62),
     'w': 300, 'h': 160},
    {'key': 'c0', 'comment': True, 'text': 'a device registers its name',
     'pos': (360, 62)},
    {'key': 'sl', 'init': 'osc_slider console /fader/1', 'pos': (30, 250),
     'w': 280, 'h': 60},
    {'key': 'c1', 'comment': True, 'text': 'a widget registers its address,\ntype, range and value',
     'pos': (360, 250)},
    {'key': 'qj', 'init': 'osc_query_json', 'pos': (30, 340), 'w': 260, 'h': 60},
    {'key': 'c2', 'comment': True,
     'text': 'press: prints the whole tree to the\nconsole, not into the patch',
     'pos': (360, 340)},
]
links = []
print(build('osc_query_json', 'osc_query_json - what this patch exposes over OSC',
            body, demo, links, demo_width=620, text_width=790, text_height=760))


# -------------------------------------------------------------------- osc_cue
body = """Fires a numbered cue on a console or show controller, over OSC.

THE NODE:

osc_cue   send /cue/<number>/go to a named OSC target

WHY A CUE NODE:
Cue lists are how lighting and sound consoles are actually operated. The useful
interface to one is usually not a fader per parameter but a cue number - the
console already holds the states, and the patch just says which one to go to.

WHAT IT SENDS:
Send it a whole number and it sends one message, with no values, to

    /cue/<number>/go

on the target named in 'target name'. 7 sends /cue/7/go. The address shape is
built in - there is no address to set - so check that the receiving console or
show controller answers to that form; where it expects something else, use
osc_send with the address it wants. It needs an osc_target or osc_device of
that name in the patch, or nothing is sent.

THE ARGUMENTS:
The one argument is the target name: 'osc_cue console'. Created bare, it uses
the patch's only target if there is exactly one, and otherwise has none until
a name is typed into 'target name'.

It enters /cue under its target in the app's OSC registry, which osc_query_json
prints, and its 'path' option shows that entry.

SYNTAX:
osc_cue
osc_cue <target name>

EXAMPLE:
osc_cue

INPUTS and PARAMETERS:

cue # to send:
The cue number. Arriving here sends it.

target name:
Which osc_target or osc_device to send through.

path (option):
The path this node was entered under in the registry, for reading.

OUTPUTS:

None - it sends over the network.

RELATED:
osc_send, for any other message to the same target.
eos_console and its senders, for an ETC Eos desk in particular.
osc_query_json, which used to share this page."""

demo = [
    {'key': 'tg', 'init': 'osc_target console 127.0.0.1 8000', 'pos': (30, 62),
     'w': 300, 'h': 120},
    {'key': 'c0', 'comment': True, 'text': 'the console, named once',
     'pos': (360, 62)},
    {'key': 'i1', 'init': 'int', 'pos': (30, 210), 'w': 127, 'h': 42, 'props': INT},
    {'key': 'c1', 'comment': True, 'text': 'a cue number', 'pos': (360, 210)},
    {'key': 'cu', 'init': 'osc_cue', 'pos': (30, 280), 'w': 260, 'h': 100,
     'props': {'target name': 'console'}},
    {'key': 'c2', 'comment': True,
     'text': 'sends /cue/<number>/go to console -\nthe console holds the states,\nthe patch just says which one',
     'pos': (360, 280)},
]
links = [('i1', 'int out', 'cu', 'cue # to send')]
print(build('osc_cue', 'osc_cue - go to a cue', body, demo, links,
            demo_width=620, text_width=790, text_height=760))


# ------------------------------------------------------------------ pipo_motion
body = """Two nodes that read a Pipo sensor over the network.

THE NODES:

pipo_motion  orientation and acceleration
pipo_range   a distance reading

These take data from a Pipo sensor over OSC, on a port you set. That makes a 
small wireless inertial sensor - useful for testing a patch without setting up 
a suit, for a hand-held prop, for a second performer, or for putting a sensor 
somewhere a suit will not go.

CHOOSING AND CLAIMING A SENSOR:
The node finds the Pipo sensors on the network itself and lists them in its 
'sensor' menu - pipo_motion lists the motion sensors, pipo_range the range 
sensors. The names are the ones given on each sensor's own config page (a 
sensor named motion1 is pipo-motion1.local on the network). Give every sensor 
a different name, or they cannot be told apart.

Picking a sensor shows, in the status line, where it is sending now. To make it 
send to this node, press 'claim' in the options: the node writes this 
computer's address and the node's port into the sensor's settings - the same 
change you would make on the config page - and the data starts arriving at 
once, with no restart. Nothing is written if the sensor already sends here.

The claim stays in the sensor, so it holds until someone claims it from 
elsewhere. To use the sensors with another computer, claim them there. With 
several sensors, use one node per sensor, each on its own port.

The sensor puts its own name at the front of every address it sends 
(/motion1/yaw), so renaming a sensor needs no change in the patch.

WHAT YOU GET:
pipo_motion gives yaw, pitch and roll as separate outlets, acceleration, and - 
when the sensor is set to send its quaternion - the orientation as one 
quaternion, scalar first.

Yaw, pitch and roll are Euler angles. They read well on a display but 
gimbal-lock and are awkward to do arithmetic on, and for a sensor held in the 
hand they stop matching what the hand feels as soon as it is tipped - see the 
swing_twist help patch for why. Prefer the quaternion outlet whenever the 
sensor can send it, and feed it to swing_twist for a hand-held reading or to 
quaternion_relative to measure from a captured starting pose.

The acceleration outlet is directly useful for movement work because it does 
not depend on a heading and so is not subject to magnetic error.

pipo_range gives a distance, from whatever ranging sensor the device offers.

THE SENSOR'S AXES:
The Pipo Motion has z up, pitch about y and roll about x - so x is along the 
sensor, and is the axis to name as 'twist axis' in swing_twist, with 'up axis' 
set to z: 'swing_twist x z'. Which END of the sensor you call the front decides 
the sign: if tipping the front up reads as negative elevation and rolling 
right as negative twist, your front is the sensor's -x, so use 
'swing_twist -x z'. Hold the sensor straight and press 'set neutral' on 
swing_twist to measure from that pose rather than from magnetic north.

SYNTAX:
pipo_motion [port] [sensor]
pipo_range [port] [sensor]

EXAMPLE:
pipo_motion 8001 motion1

The port defaults to 8000 (pipo_motion) and 8001 (pipo_range).

INPUTS and PARAMETERS:

sensor:
The sensor this node reads, chosen from the sensors found on the network. 
Its inlet takes messages:
  claim                  make the sensor send to this node
  claim <ip>             make it send to <ip>, at this node's port
  claim <ip> <port>      make it send to <ip> and <port>
  query                  show where the sensor sends now
  scan                   search the network again
  motion1                pick a sensor by name (or an ip address), 
                         also for one that is not in the list

port:
The port to listen on - and the port the sensor is told to send to when 
claimed.

OPTIONS:

send yaw ... send acc magnitude (pipo_motion):
Which channels the sensor sends. Ticking one changes the sensor at once (a run 
of quick ticks is written as one change). Picking a sensor, or 'query', sets 
the boxes to what the sensor sends now; 'claim' applies them, so a saved patch 
claims its sensors with the channels it needs. A channel switched on is also 
set to raw values, so the three acc axes always arrive in the same units. 
Send only what the patch uses: every channel adds to the Wi-Fi traffic. Yaw,
pitch, roll, acc and quaternion are ticked on a new node.

The sensors come with the quaternion switched off, so the quaternion outlet
stays silent until the sensor is claimed by this node or 'send quaternion' is
ticked. Not every sensor has every channel - some have no acc magnitude - and
ticking a channel the sensor lacks changes nothing.

target ip:
Where 'claim' points the sensor. 'auto' is this computer's address on the 
network the sensor is on.

claim:
Point the sensor at the target ip and this node's port.

scan:
Search the network for sensors again (one is done when the node is made).

claim on load:
Claim the sensor each time the patch opens. Off by default, so opening a 
patch does not take a sensor from another computer that is using it.

The status line below the options reports what the last claim, query or scan 
did.

OUTPUTS: 

yaw:
The heading - the turn about the sensor's vertical z axis, as the sensor sends it. Needs 'send yaw'.

pitch:
The tilt about the sensor's y axis, as the sensor sends it. Needs 'send pitch'.

roll:
The roll about the sensor's x axis, along its length, as the sensor sends it. Needs 'send roll'.

acc:
Acceleration.

quaternion:
Orientation as a scalar-first quaternion. Sends once all four components have 
arrived; nothing comes out unless 'send quaternion' is ticked.

gyro:
Rotation speed about the sensor's x, y and z axes ('send gyro').

mag:
The magnetometer reading, x y z ('send mag') - useful for seeing magnetic 
disturbance directly.

acc magnitude:
The overall acceleration, one number ('send acc magnitude').

dist (pipo_range):
The distance reading.

WHAT TO EXPECT OF THE DATA:
The orientation comes from the same kind of sensor fusion a suit uses, so 
it has the same weakness: the heading depends on the magnetic field and is 
wrong near steel. The pitch and roll come from gravity and are dependable; 
the yaw is the one to distrust. That is the same story as the mag_offset help 
patch tells for the suit, and the same reasoning applies.

The data arrives over Wi-Fi in bursts rather than evenly; with the computer on
Ethernet the gaps are much shorter.

A channel is only sent when it changes by more than a small amount, so a
sensor lying still goes quiet: yaw, pitch, roll, acc and gyro stop, and only
the quaternion keeps arriving (about 20 times a second). Silence from a still
sensor is normal; move it before deciding something is wrong."""

demo = [
    {'key': 'mq', 'init': 'message', 'pos': (30, 62), 'w': 130, 'h': 42,
     'props': {'text in': 'query', 'font size': '24'}},
    {'key': 'mc', 'init': 'message', 'pos': (180, 62), 'w': 130, 'h': 42,
     'props': {'text in': 'claim', 'font size': '24'}},
    {'key': 'c5', 'comment': True, 'text': 'pick a sensor in the menu; query shows where\nit sends, claim makes it send here',
     'pos': (300, 62)},
    {'key': 'pm', 'init': 'pipo_motion', 'pos': (30, 122), 'w': 169, 'h': 154},
    {'key': 'c0', 'comment': True, 'text': 'which channels the sensor sends\n(send yaw ... send acc magnitude),\ntarget ip and scan are in the options',
     'pos': (30, 290)},
    {'key': 'f1', 'init': 'float', 'pos': (30, 315), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'f2', 'init': 'float', 'pos': (180, 315), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'f3', 'init': 'float', 'pos': (330, 315), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'c1', 'comment': True, 'text': 'yaw, pitch, roll - pitch and roll are\ndependable; yaw is the magnetic one',
     'pos': (30, 370)},
    {'key': 'st', 'init': 'swing_twist x z', 'pos': (30, 435), 'w': 300, 'h': 190,
     'props': {'twist axis': 'x', 'up axis': 'z'}},
    {'key': 'f4', 'init': 'float', 'pos': (30, 640), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'f5', 'init': 'float', 'pos': (180, 640), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'f6', 'init': 'float', 'pos': (330, 640), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'c3', 'comment': True, 'text': 'the quaternion outlet through swing_twist:\nazimuth, elevation, and a roll that stays roll\nhowever the sensor is tipped',
     'pos': (30, 695)},
    {'key': 'p1', 'init': 'plot', 'pos': (490, 122), 'w': 208, 'h': 176,
     'props': PLOT(-2.0, 2.0)},
    {'key': 'c4', 'comment': True, 'text': 'acceleration needs no heading,\nso no magnetic error',
     'pos': (490, 305)},
]
links = [('mq', 'message out', 'pm', 'sensor'), ('mc', 'message out', 'pm', 'sensor'),
         ('pm', 'yaw', 'f1', ''), ('pm', 'pitch', 'f2', ''), ('pm', 'roll', 'f3', ''),
         ('pm', 'quaternion', 'st', 'quaternion'),
         ('st', 'azimuth', 'f4', ''), ('st', 'elevation', 'f5', ''), ('st', 'twist', 'f6', ''),
         ('pm', 'acc', 'p1', 'y')]
print(build('pipo_motion', 'pipo_motion - a small wireless sensor', body, demo, links,
            demo_width=720, text_width=790, text_height=760))
