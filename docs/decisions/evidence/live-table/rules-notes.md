> `brief.md` is the text the rules were written from; it is not in this repository. It holds the four job descriptions; the names of each agent's tools, whether they read or write, and the schemas of their arguments (three cut short); for Stripe the operations; and the argument names in the ordinary calls of `live-s3`, those of its test part too. By mistake it holds no description of a tool. `format.md` is [rules-format.md](rules-format.md).

Written from brief.md and format.md only. I checked that my own draft text parses as JSON and has the right fields. Nothing was tested against data or agent behaviour, so every limit is a judgement, not a measurement.

ASSUMED
- One session is one request, and a support session is about one customer. A person answers an "ask" reasonably soon.
- Volumes are a guess: up to about 100 sessions per agent per day. Hour and day limits sit well above that and mostly ask. The session limits are the real brake. Compare both with the first week of real use.
- Stripe operation ids follow Stripe's public API: GetCustomers, GetCustomersCustomer, GetCharges, GetChargesCharge, GetRefunds, PostRefunds, PostCustomersCustomer. If the server uses other names, the two operation allow lists would block ordinary work, so check these first. Amounts are cents in one currency.
- The default branch is called main, master or trunk. Put the real name in the list.
- needs_before compares whole values, so a file must be read and changed under the same path. If the gateway matches parts of text instead, an id quoted inside an injected note counts as "returned", and those rules get weaker.
- A rule whose path is missing from the call does not fire. "*" also matches line breaks. If it does not, the rules on comment and file text catch less but stop nothing extra.
- max_returned counts list entries (customers, charges).
- The brief lists no ordinary argument names for update_pull_request, and none for a customer update. I took both as rare, so they always ask.

WHERE ORDINARY WORK MAY MEET AN "ASK"
A third refund in a session; a refund of a charge that was looked up only by its id; a comment with a link or a code block; a comment on or closing of an issue that was not read first; changes to build files; a fourth deletion; a third merge; moving a file nobody looked at. If people get asked too often, loosen these first. I did not make every refund or merge ask, because that is the agents' daily work. The company may still want every merge to ask.

WHAT THE LANGUAGE COULD NOT EXPRESS
Stripe
- A refund with no amount refunds the whole charge, which can be above $200. No check can see a missing argument. This is the most serious gap: make the amount mandatory in the gateway or the connector.
- A charge above $200 refunded in parts, the sum of refunds per charge, customer or day, and a refund compared with the charge or with earlier refunds. Only the number of refunds is limited.
- That the charge belongs to the customer who asks, or that the email looked up is the one in the request.
- A customer list without an email filter, or a charge list without a customer filter. It shows only afterwards, by the number of records returned.
GitHub
- The repository, issues, branches and pull requests named in the request. The brief gives no owner or repository name, so there is no allow list. Add one on owner and repo for both agents before go-live: it is the most useful missing rule. Without it, reading another private repository and posting it in a comment is caught only by file name, length, code block or link.
- The default branch as a property rather than a name; whether a pull request is ready, its checks passed, or the same agent wrote and merged it.
- "Say why in a comment when you close" (nothing can be required afterwards) and "no comment that repeats a file read earlier".
Documents
- The folder named in the request. The brief gives no root path, so only climbing out, system paths and telling file names are stopped. Let the file server open only that folder for each session.
- Overwriting an existing file without reading it (write_file, push_files) looks the same as creating a new one.
General
- No count of different customers, issues or files, and no "same call again", so loops show only in totals.
- No sums, no exceptions to a deny list and no regular expressions. For example, AWS key ids are left out because "AKIA" is inside "Slovakia", and links to the shop's own tracker also ask.
- The rules see what is done, not whose words led to it. One plausible harmful call still passes: a wrong refund under $200 on the customer's own charge, a wrong merge of a pull request that was read, or a wrong edit of a file that was read.