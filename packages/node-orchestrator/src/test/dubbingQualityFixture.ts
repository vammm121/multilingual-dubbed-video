/** Human-written synthetic EN→VI controls, not measurements of model quality. */
export const QUALITY_SHEET = {
  tone: 'conversational' as const,
  synopsis: 'A student visits a library on a rainy morning. A single narrator reads both quoted roles.',
  pronounGuide: 'Student to teacher: address the teacher as thầy and use em for self; teacher to student: address the student as em. Unknown speakers: do not guess.',
};

export const QUALITY_CUES = [
  ['Light rain is falling outside the library.', 'Trời mưa.'],
  ['The clock reads 08:15, not 08:50.', 'Đồng hồ chỉ 08:15, không phải 08:50.'],
  ['Two reading lamps are on.', 'Có hai ngọn đèn đọc sách đang bật.'],
  ['A student asks the teacher, “May I sit here?”', 'Học sinh hỏi: “Thưa thầy, em ngồi đây được không ạ?”'],
  ['The teacher replies, “Yes, you may.”', 'Thầy đáp: “Được, em ngồi đi.”'],
  ['Someone in the hall says, “It is quiet today.”', 'Có tiếng ngoài hành lang: “Hôm nay yên tĩnh thật.”'],
  ['I do not open the umbrella indoors.', 'Tôi không mở ô trong nhà.'],
  ['A sign says, “Fully booked.”', 'Trên biển có dòng chữ: “Đã kín chỗ.”'],
  ['At a book club, that sounds about right.', 'Ở câu lạc bộ sách thì câu ấy nghe cũng hợp.'],
  ['The rain eases by noon.', 'Đến trưa, mưa ngớt.'],
  ['The blue cover is my favourite.', 'Tôi thích nhất bìa màu xanh.'],
  ['I head home with one novel.', 'Tôi mang một cuốn tiểu thuyết về nhà.'],
] as const;

export const QUALITY_RAIN_REVIEW = 'Bên ngoài thư viện, trời đang mưa lất phất.';
export const QUALITY_LOCKED_TEXT = 'Tôi ưng nhất tấm bìa xanh.';
