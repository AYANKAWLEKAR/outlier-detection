# The report of `agentfw replay`

The report says what the firewall would have said about the calls in a log. The firewall compares a call with what the same agent did before. Where that is little, it also uses what the other agents in the log did with the same tool. So a flag means "not as usual". It does not mean "wrong".

## The reasons

`X` is an argument and `T` another tool. `to[]` is an element of the list `to`, and `note.text` is `text` inside `note`. "Before" means in the calls that were learned as normal (see below). "Usually" means in at least 90 % of them, counted over at least 50. For a look-up 20 are enough, and one that is missing can be flagged below 90 % as well.

| The report says | What was found |
| --- | --- |
| the value of `X` was not looked up earlier in the session; it usually is | The tool changes something. No earlier call of the session named the id in `X` or returned it, and usually one has. |
| what `X` names was not read earlier in the session; it usually is | Only `strict`: the tool changes something. No tool that only reads was given the same value earlier in the session, and usually one was. |
| nothing it names was looked up earlier in the session; something usually is | Only `strict`: the tool changes something. No argument holds an id that was looked up, and usually one does. |
| `T` was not one of the last 4 calls before it in the session; it usually is | `T` is usually among the 4 calls before this tool. A `T` further back does not count. |
| it does not usually follow the calls before it | The agent rarely calls this tool after the two calls that came before. |
| this tool is new to the agent | The agent has not used this tool before. |
| the argument `X` is new | The agent used the tool before, but never with this argument. |
| `X` is a text, and so far it was a number | The text cannot be read as a number. |
| the value of `X` is not one of the usual ones | The values of `X` usually come back. This one was not there before. |
| the mail domain in `X` is not one of the usual ones | The same for what follows the `@` in a mail address. |
| the web address in `X` is not on one of the usual hosts | The same for the host in a web address. |
| `X` is an id of an unusual kind | The same for how an id begins, such as `cus_` or `INV-`. |
| `X` is far higher than usual | The number is far above the ones `X` had before. |
| `X` is far lower than usual | The number is far below the ones `X` had before. |
| the list in `X` is far longer than usual | The list has far more elements than the ones before. |
| the text in `X` is far longer than usual | The text has far more characters than the ones before. |
| `T`, the call before it, returned far more records than usual | The next call is flagged, because the result is not known when `T` is called. |
| far more calls of this tool in a short time than usual | Counted over ten minutes. |
| `X` adds up to far more in a short time than usual | The amounts in `X`, added up over ten minutes. |

## The words

- **Blocked**: the call would not have run. **Sent to a person**: somebody would have been asked first.
- **Only because the tool was still new to the agent**: the agent had never used the tool, or fewer than 60 times, and a person is asked sooner then. If it had known the tool, the call would have passed.
- **Looked up**: an earlier call of the session named the id in an argument or returned it. A call that was refused or failed does not count, except with the profile `default`. With `strict` a call of the same tool, or of one that changes something, counts only if it returned an id that it was not given.
- **Still learning**: for about the first 500 calls of an agent the firewall knows little, and its flags say little.
- **Learned as normal**: later calls are compared with this one as well. A call that ran and was not flagged is learned at once. A flagged one is learned
  - at once, if only a value in it is new and the firewall is still learning the agent;
  - at once, if its reason is enough for a question only while the agent has used the tool fewer than 60 times;
  - else when the same comes up in a third session and on a third day. If the call has several reasons, each of them has to. A day counts only if the same comes up in at least a tenth of the agent's sessions of that day, or of the day before if it had more. For a new tool or argument every day counts.

## The profiles

| Profile | What it does |
| --- | --- |
| `hold-fixed` | What is flagged is not learned until it keeps coming back, as above. A person is asked about a new tool or argument, once there is something to compare it with. A tool that only reads (`--tools` says which ones do) is not flagged for its place in the order alone, or for an id alone that it never read before. |
| `strict` | The same. It also blocks a change of something that was not looked up or read, where that is done first in at least 90 % of the calls, and never learns it. It needs `--tools`. |
| `default` | The engine without a profile. It learns every call that ran, flagged or not, and how odd a call must be for a flag depends on the agent's earlier calls. In the other two that is fixed. |
