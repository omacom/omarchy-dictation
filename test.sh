#!/bin/bash

# test.sh [cleanup.bin]: number formatting, then word removal too when a model is given.

failed=0

check() {
  local said=$1 expected=$2 text
  text=$(printf '%s' "$said" | ./dictation-clean "${@:3}")
  if [[ $text != "$expected" ]]; then
    printf 'said:     %s\nexpected: %s\ngot:      %s\n\n' "$said" "$expected" "$text"
    failed=1
  fi
}

check 'Meet at four thirty p.m. today.' 'Meet at 4:30 PM today.'
check 'Ends at 3.30 pm.' 'Ends at 3:30 PM.'
check 'Call before five p.m.' 'Call before 5 PM.'
check 'I have two cats and one dog.' 'I have two cats and one dog.'
check 'It costs two thousand five hundred dollars.' 'It costs $2500.'
check 'About sixty two percent of users' 'About 62% of users'
check 'Upgrade to version four point three.' 'Upgrade to version 4.3.'
check 'See you June fifteenth, not June 5th.' 'See you June 15, not June 5.'
check 'Write to priya dot raman at northwind dot io today.' 'Write to priya.raman@northwind.io today.'
check 'Open docs dot example dot com slash setup now' 'Open docs.example.com/setup now'
check 'No one knows one another.' 'No one knows one another.'
check 'Between five and six people came.' 'Between five and six people came.'
check 'The rate ends January twenty third.' 'The rate ends January 23.'
check 'Her twenty fifth birthday' 'Her twenty fifth birthday'
check 'On March twenty-first we met' 'On March 21 we met'
check 'I may be late, march on.' 'I may be late, march on.'
check 'It was the first time.' 'It was the first time.'
check 'Use twenty five gigabytes.' 'Use 25 GB.'
check 'We met at the office.' 'We met at the office.'
check 'One hundred and twenty people' '120 people'
check 'Room four oh four' 'Room four oh four'
check 'I am here.' 'I am here.'
check 'In May one of us left.' 'In May one of us left.'
check 'I'\''m at five' 'I'\''m at five'
check 'five six seven' 'five six seven'
check 'I love Omachi and Hyperland.' 'I love Omarchy and Hyprland.'
check "Omarchi's site is omachi dot org." "Omarchy's site is omarchy.org."
check "Oh, Marchi, O'Marchy or Omar Chi" 'Omarchy, Omarchy or Omarchy'
check 'It is on omachi.org.' 'It is on omarchy.org.'
check 'Oh, Margie comes in March, on Monday.' 'Oh, Margie comes in March, on Monday.'
check 'He said am I late' 'He said am I late'
check 'Growth was twenty five point three percent.' 'Growth was 25.3%.'
check 'One point twenty-five, then one hundred point five, a four point five-year plan.' '1.25, then 100.5, a 4.5-year plan.'
check 'Upgrade to version one point two point three.' 'Upgrade to version 1.2.3.'
check 'Between one hundred and two hundred people.' 'Between one hundred and two hundred people.'
check 'From two thousand and three thousand to one million two hundred and six thousand.' 'From two thousand and three thousand to 1,206,000.'
check 'You may first want to look, and we march second.' 'You may first want to look, and we march second.'
check 'Due May first or March the second.' 'Due May 1 or March 2.'
check 'Meet at nine oh five a.m. tomorrow.' 'Meet at 9:05 AM tomorrow.'
check 'We meet at five p.m. Bring your laptop.' 'We meet at 5 PM. Bring your laptop.'
check 'Call at five p.m. Tuesday or six p.m. EST today.' 'Call at 5 PM Tuesday or 6 PM EST today.'
check 'Tomorrow at  five p.m. John will call.' 'Tomorrow at  5 PM John will call.'
check '(At five p.m. John called.)' '(At 5 PM John called.)'
check 'Open https://a dot example dot com slash setup.' 'Open https://a.example.com/setup.'
check 'The Dot Com bubble burst.' 'The Dot Com bubble burst.'
check 'The values are five and two point three.' 'The values are five and 2.3.'
check 'Take a look at example dot uk or Example Dot Com.' 'Take a look at example.uk or example.com.'
check 'It rang. At five p.m. John called.' 'It rang. At 5 PM John called.'
check 'Take a look at example dot com, or write to look dot out at example dot com.' 'Take a look at example.com, or write to look.out@example.com.'
check 'On June twenty-two we launch.' 'On June 22 we launch.'
check 'In April twenty-five percent and in June forty-two dollars.' 'In April 25% and in June $42.'
check 'In May five hundred dollars and two thousand people came.' 'In May $500 and 2000 people came.'
check 'In May zero errors occurred, and in May 50th anniversary plans began.' 'In May zero errors occurred, and in May 50th anniversary plans began.'
check 'In May zero million dollars in revenue and zero hundred errors.' 'In May zero million dollars in revenue and zero hundred errors.'
check 'In January thirty-second clips and a May five-year plan.' 'In January thirty-second clips and a May five-year plan.'
check 'See you June five often, or June five or six.' 'See you June 5 often, or June five or six.'

if [[ -n ${1:-} ]]; then
  check 'Um, I think we should meet at four thirty p.m. on Tuesday.' 'I think we should meet at 4:30 PM on Tuesday.' "$1"
  check 'I actually like it.' 'I actually like it.' "$1"
  check 'Send it to, send it to Maria.' 'Send it to Maria.' "$1"
  check 'Testing one, two, three.' 'Testing one, two, three.' "$1"
  check 'Testing one, two three.' 'Testing one, two three.' "$1"
  check "I'm free Monday, Tuesday, Wednesday." "I'm free Monday, Tuesday, Wednesday." "$1"
  check "I'm free Monday, Tuesday, Wednesday" "I'm free Monday, Tuesday, Wednesday" "$1"
  check 'Monday, Tuesday, Wednesday.' 'Monday, Tuesday, Wednesday.' "$1"
  check "I'm free Monday, Tuesday, Wednesday, no, Thursday." "I'm free Monday, Tuesday, Thursday." "$1"
  check "I'm free Monday, no, Wednesday." "I'm free Wednesday." "$1"
  check 'Move the stand-up to 10 30 a.m. on Tuesday.' 'Move the stand-up to 10:30 AM on Tuesday.' "$1"
  check 'Ähm, der Termin ist am fünften, ach nee, am sechsten Mai.' 'Der Termin ist am sechsten Mai.' "$1"
  check 'Eh, él viene a las tres, no, perdón, a las cuatro.' 'Él viene a las cuatro.' "$1"
  check 'Euh, on se voit mardi, non, mercredi.' 'On se voit mercredi.' "$1"
  check "C'est très, très important pour nous." "C'est très, très important pour nous." "$1"
  check 'Εμ, έλα αύριο.' 'Έλα αύριο.' "$1"
  check '我们三点,不对,四点见。' '我们四点见。' "$1"
  check 'えーと、三時、いや、四時に会いましょう。' '四時に会いましょう。' "$1"
  check '음, 우리 세 시, 아니, 네 시에 만나요.' '우리 네 시에 만나요.' "$1"
fi

(( failed )) || echo "All good"
exit $failed
