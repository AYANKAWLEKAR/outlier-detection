# The report of `agentfw replay`

The report says what the firewall would have said about the calls in a log. The firewall compares a call with what the same agent did before. Where that is little, it also uses what the other agents in the log did with the same tool. So a flag means "not as usual". It does not mean "wrong".

## The reasons

`X` is an argument and `T` another tool. `to[]` is an element of the list `to`, and `note.text` is `text` inside `note`.

- **Before** means in the calls that were learned as normal (see below).
- **Usually**, said of a step, means before at least 90 % of those calls, counted over at least 50, or before a session's first call of the tool in at least 95 % of at least 20 sessions. Said of a read it means in at least 90 % of the sessions, counted over at least 50 calls, and said of a look-up in at least half of the sessions, counted over at least 20 calls.
- **New** and **for the first time** mean that no such call has been learned yet. So the same thing can be new more than once. A value of an argument is new again once 10,000 others have been used after it (not with `default`).

A call can have more than one reason. The report names one: first a look-up, a read or a step that is missing, where it comes first at least 90 % of the time, then what is most unusual.

| The report says | What was found |
| --- | --- |
| the value of `X` was not looked up earlier in the session; it usually is | The tool changes something. The id in `X` was not looked up (see "The words"), and usually it is. |
| the value of `X` is usually looked up earlier in the session; this one is in a form that the firewall does not know as an id, so it cannot tell | The same, but the firewall knows an id by its form (`agentfw replay --help` lists them), and one in another form only from `result_ids`. This one was in none of those. An argument or a `result` may have had it. `strict` also knows what another tool was given, if that tool is not said to write. |
| what `X` names was not read earlier in the session; it usually is | Only `strict`: the tool changes something. No tool that only reads was given the same value earlier in the session, and usually one was. |
| nothing it names was looked up earlier in the session; something usually is | Only `strict`: the tool changes something. No argument holds an id that was looked up, and at least 90 % of the time one does. |
| no call of `T` ran before it in the session; one usually does | `T` is usually among the 4 calls before this tool, or nearly all sessions had called it at some point before their first call of this tool. A `T` that failed counts. The first call of the tool in a session can be held to less than the later ones, see "The rules". |
| `T` was not one of the last 4 calls that ran before it in the session; it usually is | The same, but here `T` ran further back. For a tool that usually has it among the 4 calls before, that is not enough. |
| it does not usually come at this point of a session | The agent rarely calls this tool after the last two calls, or rarely begins a session with it. If these two came up fewer than 20 times, only the last one counts, and if that is not enough, how often the agent uses the tool at all. What a session does again after the same two calls counts once. |
| this tool is new to the agent | The agent has not used this tool before. For that alone a person is asked. Where a call was blocked, its place in the session was unusual as well. |
| the argument `X` is new | The agent used the tool before, but never with this argument, or only without a value, or never with anything in this list. Nobody is asked about a new argument or a new tool where new ones are usual: where more than 15 % of the latest calls brought one, or of the latest 64 sessions, if it was three or more. What the first ten sessions brought does not count there. A new argument inside `metadata` is compared with the others inside `metadata`. (With `default` nobody is asked in any case.) |
| more than 16 things in its arguments are new or unusual | New arguments, unusual texts and switches, counted together. Only the first 16 by name are looked at one by one, and the most unusual is not one of them. |
| `X` holds a text where a number is usual | Nearly all values of `X` were numbers. A text that can be read as a number counts as one. |
| `X` holds a text that is no id, address or link, which is rare there | At most 15 % of the latest calls with `X` brought such a text, and of the latest 64 sessions, if it was three or more. |
| `X` holds a long text for the first time | 40 characters or more, where no text as long came before. |
| the switch `X` is turned the other way for the first time | `X` was always `true` or 1, or always `false` or 0. |
| the value of `X` is not one of the usual ones | The firewall does not know this value, and few of those that sessions used before were new then. (One that another session has used since is not counted.) Or this session used `X` on an earlier day as well, and on such later days new values are rare. A new value alone is no reason where new ones are usual: where more than 15 % of the latest 64 sessions, and at least three, brought one. While only one session has used `X`, no other is held to its values. A session counts each value once, however often it repeats it. The firewall does not keep the values of the first ten calls with `X`: they only show what kind of argument it is. |
| the mail domain in `X` is not one of the usual ones | The same for what follows the `@` in a mail address, but here the first ones are kept as well. |
| the web address in `X` is not on one of the usual hosts | The same for the host in a web address, from the first one on. |
| `X` is an id of an unusual kind | The same for how an id begins, such as `cus_` or `INV-`, from the first one on. |
| `X` is higher than usual | The number is far above most of the ones `X` had before, compared with how much those differ. Where they were all alike, a small step is enough. |
| `X` is lower than usual | The same below them. |
| the list in `X` is longer than usual | The same for how many elements a list has. |
| the text in `X` is longer than usual | The same for how many characters a text has. Of texts of 40 characters or more. |
| far more new values of `X` in one day than were learned on the days before | The tool only reads, as `--tools` says. On that day the agent asked it for more than three times as many new values of `X` as were learned on any of the last seven days that had some. |
| `T`, the last call that ran before it, returned more records than usual | The next call is flagged, because the result is not known when `T` is called. If that one was refused, a person is asked about the one after it, except with `default`. |
| more calls of this tool in a short time than usual | Counted over ten minutes, refused calls as well. |
| `X` adds up to more in a short time than usual | The amounts in `X`, added up over ten minutes: the one of this call and those of the calls that were learned. The ones of refused calls are left out, and those of flagged calls that were not learned as well. |
| nothing in it stands out, but the line for a flag is very low for this agent | Only `default`: there the line depends on the agent's earlier calls. Where these were all much alike, a call can be flagged that is like them too. |

A call that the log says was refused is judged and counted here like any other: the firewall says what it thinks of a call before it runs. With the profile `default` the words "that ran" are missing: there a refused call counts as well. Where this page counts sessions, `default` counts calls.

## The rules

A rule is listed as long as a call that breaks it is flagged. How odd such a call is depends on how often the rule was kept: from 95 % on it is blocked, from 85 % on a person is asked (from 50 % on while the tool is new to the agent). Where a look-up or a read is missing, `strict` blocks from 90 % on. With `default` the agent has lines of its own, and a look-up that comes first less than half of the time is not listed.

- **The `X` of `T` was looked up earlier in the session 88 % of the time (460 cases)**, and **what the `X` of `T` names was read**: the share goes by sessions. One that always did it first counts for the rule, one that never did against it, and one that did both for both. A session that goes on for days counts again every day. The cases say how much there is to go by. A call of `T` is a case where it names something that `T` was not given before in the session. So a session that changes one record ten times is one case, not ten. While there are fewer than 20 cases of a look-up, or fewer than 50 of a read, the share is what it would be if one more case had broken the rule: nine that all kept to it are 90 %. (With `default` every call is a case, and the share goes by them. So it does while there is only one session.)
- **`T` named something that was looked up earlier in the session 98 % of the time (460 cases)**: only `strict`. A person is asked about a call of `T` that names nothing that was looked up. It is counted in the same way.
- **`T` comes after `S`, at most 4 calls later, in 96 % of 2,400 calls**: before so many of the learned calls of `T`, `S` was one of the last 4 calls. Here every call counts, however many a session has.
- **But before the first one of a session only in 81 %**, or **and before the first one of a session in 99 %**: a session can begin in another way than it goes on. So its first call of `T` is also compared with the first ones of the other sessions, once there are 10 of them. In so many of these sessions `S` had been called at some point before. If that is less, it is what a first call without `S` among the last 4 calls is held to: an `S` further back is missing there as well, even if all sessions begin like that. If it is more, it is what a first call without any `S` before it is held to. The report has the second number only where it leads to another answer.
- **A session's first call of `T` comes after one of `S` in 98 % of 240 sessions**: here only the first call is held to it, and an `S` at any point before is enough. This takes 95 % of at least 20 sessions. (Not with `default`.)

## The words

- **Session**: one run of the agent for one task. The firewall compares the tasks of an agent with each other, so each of them needs a session of its own. One that goes on for days counts once a day (UTC). Where an agent works on one case after the other in a session that never ends, a person is asked about each new one that takes it about seven calls or more. Of several sessions that go on, one that takes up something new less often than about once a week is asked about it, and less often than about once a month it is stopped. Once the firewall knows the agent none of that is learned: it takes three sessions, see below.
- **Blocked**: the call would not have run. **Sent to a person**: somebody would have been asked first.
- **Only because the tool was still new to the agent**: the agent had never used the tool, or fewer than 60 times, and a person is asked sooner then. What was found would not be enough for a question about a tool that the agent knows.
- **Looked up**: an earlier call of the same agent in the session named the id in an argument or returned it, as a whole value and in a form that the firewall knows (in `result_ids` in any form). Of a result the first 256 ids are read. What another agent looked up does not count, even under the same session name. A call that was refused or failed does not count, except with the profile `default`. With `strict` an argument counts in any form, but a call of the same tool, or of one that changes something, counts only if it returned an id that it was not given. What was looked up in another session never counts, not even in the one that started this one.
- **Still learning**: for about the first 500 calls of an agent the firewall does not know it yet, and its flags say little. A refused call does not count. Some repeats of a flagged one in the same session do not either, except with `default`.
- **New things**: what an agent used for the first time once the firewall knew it. A refused call used nothing. What a tool that is new itself was given in its first ten calls is not listed one by one.
- **Learned as normal**: later calls are compared with this one as well. A call is one example, however long a list it brings. A call that ran and was not flagged is learned at once. A flagged one is learned
  - never with `strict`, if a look-up or a read is missing that comes first at least 90 % of the time (but for a session with more than 2,000 different values or 64 tools);
  - at once, if only a value in it is new and the firewall is still learning the agent;
  - at once, if its reason is enough for a question only while the agent has used the tool fewer than 60 times;
  - else when the same comes up in three sessions and on three days. If the call has several reasons, each of them has to. A day counts only once the same has come up in at least 10 % of the agent's sessions so far that day, or of the day before if it had more. So the first session of a day can be enough if there was none the day before. For a new tool or argument, an unusual text and a switch every day counts.
- **The same**: the same reason for the same tool and argument, with the same value, a number of about the same size, the same missing step, or the same call before it where its place in the session is unusual. For a missing look-up or read, a new argument, an unusual text and a switch any value is the same.
- **An unusual text**: one in place of a number, an id, an address or a link, or the first long one. Once a long one was learned, others pass. About a text in place of something else a person is asked until this very text was learned, and about one of 40 characters or more every time, until more than 15 % of the latest calls bring one, or of the latest 64 sessions, if it is three or more.

## What it gets wrong

A flag goes by what is usual, and some ordinary work is not, while some bad calls look usual. These we know of. The numbers are from made-up agents, so take them as rough. (Not with `default`, which has other weak spots.)

- **A job with a list of given ids.** Where an agent usually looks an id up before it changes something, a job that is handed fifty ids and changes each of them is flagged at every one, if fewer than about one session in seven is such a job. Where its calls come fast that is so with more of them as well.
- **A young agent.** What it uses for the first time in its first sessions says little about what it does later. One that took up five new values in its first five sessions can use any other unasked until about its 27th session, and one that took up ten in its first ten until about its 60th.
- **A trial, or a job that changed.** What was usual once is not forgotten. After 30 sessions of a trial, each with a test project of its own, a person was asked about a foreign project only after about 170 sessions of real work. So replay the log from the day on which the real work began.
- **One target that nobody looks up.** An agent looks a ticket up before it writes to it, and in a quarter of its sessions it also writes to a fixed one, the team's. Then it can write to any other ticket that it did not look up.
- **An amount that is odd once in many calls.** Amounts go by calls. One that comes once in every session, beside about twenty or more others that are much alike, is flagged every time.

## The profiles

| Profile | What it does |
| --- | --- |
| `hold-fixed` | What is flagged is not learned until it keeps coming back, as above. A person is asked about a new tool or argument, an unusual text and a switch, once there is something to compare it with, and about a tool that reads far more new things in a day than before. A tool that only reads (`--tools` says which ones do) is not flagged for its place in the order alone. Once ten calls have each brought it an id that it never read before, another one is not enough for a flag either. A refused call leaves nothing behind in the session: it is no step, it makes no id known, and the answer before it is still the last one. A failed call is a step, but makes no id known. |
| `strict` | The same, but it blocks a change of something that was not looked up, or not read, where that is done first at least 90 % of the time, and never learns it. (`hold-fixed` blocks the first from 95 % on and does not check the second.) A person is asked about a change that names nothing that was looked up. With more than 2,000 different values or 64 tools in a session it cannot be sure, and asks where it would block. It needs `--tools`. |
| `default` | The engine without a profile. It learns every call that ran, flagged or not. How odd a call must be for a flag depends on the agent's earlier calls, so it can be very little; in the other two that is fixed. It asks nobody only because a tool, an argument, a text or a switch is new or because far more is read in one day than before, and it holds a session's first call of a tool to the same as the later ones. Every call is an example of its own, also one that repeats what the session did before, and so is every element of a list. A value counts as one that comes back when one session has used it twice. A refused call counts as a step, and what a refused or failed call names or returns counts as looked up. |
