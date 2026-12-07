/**
 * A real transcript: the narrated en→vi short a user reported on 2026-12-07
 * (one narrator, music under every word, 66.7 s). The 22 lines are as
 * AssemblyAI cut them (before the clause-aware splitter), with the recognizer's
 * word timings and the app's Vietnamese of each line. The user's report:
 * "the voice is shorter than the video" and "splitting sentences breaks the
 * rhythm". ElevenLabs' dub of the same video says 215 Vietnamese syllables in
 * its first 44 s where these lines have 168.
 *
 * Shared by the tests of the passes that fix it (speechFit, dubPasses,
 * sourceVoices). Word confidences are left out (the tests do not need them).
 */
import type { TranscriptSegment } from '@videodubber/shared';

type Word = [word: string, startMs: number, endMs: number];

function line(id: string, translatedText: string, words: Word[]): TranscriptSegment {
  return {
    id,
    index: Number(id.slice(4)) - 1,
    startMs: words[0]![1],
    endMs: words.at(-1)![2],
    sourceText: words.map((w) => w[0]).join(' '),
    speakerId: 'speaker_A',
    words: words.map(([word, startMs, endMs]) => ({ word, startMs, endMs })),
    translatedText,
  } as TranscriptSegment;
}

export const NARRATED_SHORT: readonly TranscriptSegment[] = [
  line('seg_0001', "Anh khoan tám mươi hai lỗ vào gỗ, vì dưới chân đồi, đạo quân đang", [["He", 176, 256], ["drilled", 256, 673], ["82", 673, 1090], ["holes", 1218, 1522], ["into", 1635, 1859], ["the", 1859, 1923], ["wood", 2019, 2324], ["because", 2356, 2644], ["down", 2677, 2917], ["the", 2917, 3061], ["hill,", 3061, 3189], ["an", 3542, 3606], ["army", 3783, 4055], ["is", 4055, 4167]]),
  line('seg_0002', "tiến thẳng về pháo đài anh.", [["marching", 4199, 4488], ["straight", 4520, 5001], ["for", 5001, 5145], ["his", 5145, 5257], ["fort.", 5322, 5626]]),
  line('seg_0003', "Trong khi người khác mài kiếm, anh vẫn ngồi một góc miệt mài khoan.", [["And", 5722, 5786], ["while", 5802, 5915], ["everyone", 6043, 6428], ["else", 6428, 6668], ["sharpens", 6668, 7005], ["swords,", 7005, 7454], ["he's", 7630, 7806], ["in", 7806, 7950], ["the", 7950, 8047], ["corner", 8047, 8447], ["still", 8447, 8864], ["drilling.", 8992, 9297]]),
  line('seg_0004', "Tướng quân hỏi: \"Ta với ngươi đánh trận hay nạo phô mai đấy?\"", [["His", 9473, 9537], ["commander", 9634, 10034], ["asks,", 10034, 10387], ["are", 10595, 10627], ["we", 10627, 10756], ["fighting", 10756, 11156], ["them", 11237, 11365], ["or", 11573, 11702], ["grating", 11718, 12022], ["cheese?", 12118, 12583]]),
  line('seg_0005', "Nhưng kỳ quái hơn.", [["But", 12856, 13016], ["it", 13016, 13160], ["gets", 13160, 13401], ["weirder.", 13497, 13898]]),
  line('seg_0006', "Anh gắn gỗ lên xe hỏa tiễn, rồi nhét vào mỗi lỗ một vật dài", [["He", 13978, 14138], ["bolts", 14218, 14539], ["the", 14539, 14683], ["wood", 14683, 14924], ["onto", 14924, 15116], ["a", 15116, 15180], ["cart,", 15180, 15581], ["and", 15661, 15757], ["into", 15757, 16046], ["every", 16126, 16350], ["hole", 16462, 16671], ["goes", 16783, 16911], ["something", 16943, 17232], ["long", 17408, 17633]]),
  line('seg_0007', "và mỏng bọc giấy, mỗi cái nối một sợi dây.", [["and", 17745, 17857], ["thin", 17905, 18194], ["wrapped", 18450, 18691], ["in", 18691, 18739], ["paper,", 18787, 19252], ["each", 19348, 19588], ["with", 19588, 19749], ["a", 19749, 19781], ["string.", 19813, 20117]]),
  line('seg_0008', "Rồi anh tết mọi sợi dây thành một dây cấm ai chạm vào.", [["Then", 20390, 20582], ["he", 20694, 20791], ["twists", 20855, 21207], ["all", 21336, 21384], ["the", 21512, 21592], ["strings", 21592, 21961], ["into", 21993, 22185], ["one", 22313, 22442], ["rope", 22554, 22810], ["nobody's", 22891, 23436], ["allowed", 23436, 23708], ["to", 23740, 23820], ["touch.", 23820, 24045]]),
  line('seg_0009', "Một lính định chạm vào liền bị anh tát mạnh đến mức cả", [["One", 24301, 24429], ["soldier", 24478, 24862], ["reaches", 24878, 25167], ["for", 25343, 25439], ["it,", 25439, 25568], ["and", 25616, 25680], ["he", 25680, 25760], ["slaps", 25760, 26209], ["his", 26209, 26289], ["hand", 26321, 26561], ["so", 26561, 26930], ["hard", 26962, 27267], ["the", 27267, 27363], ["whole", 27363, 27652]]),
  line('seg_0010', "pháo đài nghe thấy.", [["fort", 27684, 28084], ["hears", 28084, 28405], ["it.", 28405, 28533]]),
  line('seg_0011', "Đêm đó mưa như trút, anh phủ áo lên xe hỏa tiễn rồi nằm", [["That", 28709, 28886], ["night,", 28886, 29174], ["it", 29367, 29527], ["pours,", 29527, 29976], ["so", 30184, 30313], ["he", 30313, 30409], ["throws", 30409, 30729], ["his", 30729, 30858], ["coat", 30890, 31146], ["over", 31210, 31387], ["the", 31387, 31515], ["cart", 31515, 31948], ["and", 31988, 32076], ["lies", 32076, 32300]]),
  line('seg_0012', "đè lên như một chiếc ô sống.", [["on", 32332, 32477], ["top", 32477, 32733], ["of", 32733, 32829], ["it", 32877, 32925], ["like", 32974, 33118], ["a", 33118, 33134], ["human", 33198, 33535], ["umbrella.", 33535, 33887]]),
  line('seg_0013', "Một giọt nước thôi là cả đám tiêu đời.", [["One", 34176, 34304], ["drop", 34336, 34641], ["gets", 34641, 34881], ["in", 34881, 34929], ["there,", 34977, 35089], ["and", 35378, 35522], ["we're", 35522, 35731], ["all", 35843, 36067], ["dead.", 36099, 36388]]),
  line('seg_0014', "Sáng hôm sau, thang vây đập vào tường và quân địch ồ ạt xông lên.", [["The", 36564, 36596], ["next", 36596, 36885], ["morning,", 36885, 37173], ["ladders", 37446, 37751], ["slam", 37783, 38151], ["against", 38199, 38504], ["the", 38504, 38584], ["walls", 38648, 38873], ["and", 38985, 39049], ["the", 39065, 39113], ["army", 39289, 39514], ["charges.", 39546, 39995]]),
  line('seg_0015', "Mọi người hét bảo anh làm gì đi, nhưng anh chỉ nhìn chúng tiến lại gần", [["Everyone", 40331, 40668], ["screams", 40668, 41197], ["at", 41213, 41293], ["him", 41293, 41357], ["to", 41389, 41550], ["do", 41630, 41806], ["something,", 41806, 42223], ["but", 42351, 42431], ["he", 42431, 42592], ["just", 42592, 42784], ["watches", 42896, 43201], ["them", 43233, 43361], ["get", 43393, 43521], ["closer", 43569, 44018]]),
  line('seg_0016', "hơn nữa tới khi chúng chen chúc vai sát vai, gần đến mức thấy rõ cả răng.", [["and", 44114, 44179], ["closer", 44275, 44740], ["until", 44836, 45044], ["they're", 45076, 45221], ["packed", 45237, 45509], ["shoulder", 45541, 45974], ["to", 45974, 46054], ["shoulder,", 46102, 46487], ["close", 46583, 46920], ["enough", 46920, 47096], ["to", 47096, 47224], ["see", 47224, 47401], ["their", 47401, 47513], ["teeth.", 47641, 47930]]),
  line('seg_0017', "Chính lúc đó, anh giật áo, châm ngòi.", [["That's", 48186, 48443], ["when", 48443, 48539], ["he", 48539, 48667], ["rips", 48667, 49068], ["off", 49068, 49228], ["the", 49228, 49308], ["coat", 49308, 49517], ["and", 49645, 49709], ["lights", 49869, 50126], ["the", 50126, 50190], ["rope.", 50270, 50446]]),
  line('seg_0018', "Tia lửa chạy dọc dây rồi tách thành tám mươi hai ngọn lửa nhỏ, mỗi ngọn", [["The", 50607, 50687], ["spark", 50687, 51168], ["races", 51248, 51617], ["down", 51649, 51841], ["it", 51905, 52033], ["and", 52049, 52130], ["splits", 52130, 52562], ["into", 52610, 52819], ["82", 52931, 53364], ["tiny", 53492, 53941], ["flames,", 53957, 54422], ["and", 54534, 54598], ["each", 54758, 54919], ["one", 54919, 55127]]),
  line('seg_0019', "bén vào ống thuốc súng gắn trên mũi tên, biến tất cả", [["hits", 55239, 55416], ["a", 55416, 55560], ["tube", 55560, 55800], ["of", 55800, 55849], ["gunpowder", 55897, 56458], ["strapped", 56458, 56858], ["to", 56858, 57003], ["an", 57019, 57083], ["arrow,", 57179, 57484], ["turning", 57564, 57788], ["every", 58045, 58269], ["one", 58365, 58542], ["of", 58542, 58638], ["them", 58638, 58750]]),
  line('seg_0020', "thành hỏa tiễn.", [["into", 58862, 59071], ["a", 59103, 59247], ["rocket.", 59327, 59632]]),
  line('seg_0021', "Cả tám mươi hai quả cùng phóng khỏi xe hỏa tiễn, bay khắp nơi, nhưng", [["All", 59888, 60081], ["82", 60081, 60561], ["blast", 60706, 61171], ["off", 61171, 61267], ["the", 61267, 61347], ["cart", 61411, 61603], ["at", 61603, 61748], ["once,", 61748, 62068], ["flying", 62132, 62357], ["every", 62549, 62838], ["which", 62870, 62998], ["way,", 63094, 63335], ["but", 63431, 63575], ["with", 63575, 63735]]),
  line('seg_0022', "quân địch chen chúc vậy, không một quả nào trượt.", [["army", 63816, 64045], ["packed", 64078, 64357], ["that", 64472, 64685], ["tight,", 64734, 65045], ["not", 65144, 65324], ["a", 65324, 65390], ["single", 65390, 65931], ["one", 66029, 66242], ["misses.", 66357, 66669]]),
];
