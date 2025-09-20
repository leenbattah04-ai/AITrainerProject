import cv2  # استيراد مكتبة OpenCV للتعامل مع الصور والفيديو
import mediapipe as mp  # استيراد مكتبة Mediapipe لاكتشاف وتتبع الجسم
import time  # استيراد مكتبة الوقت لحساب FPS
import math  # استيراد مكتبة الرياضيات لحساب الزوايا

# تعريف كلاس لاكتشاف وتتبع وضعيات الجسم
class poseDetector():
    def __init__(self, mode=False, upBody=False, smooth=True,
                 detectionCon=0.5, trackCon=0.5):
        # تهيئة خصائص الكلاس
        self.mode = mode  # وضع ثابت أو لا
        self.upBody = upBody  # إذا نركز على الجزء العلوي من الجسم فقط
        self.smooth = smooth  # لتنعيم حركة النقاط
        self.detectionCon = detectionCon  # حد الثقة لاكتشاف الوضعية
        self.trackCon = trackCon  # حد الثقة لتتبع النقاط
        self.mpDraw = mp.solutions.drawing_utils  # أداة رسم النقاط والخطوط
        self.mpPose = mp.solutions.pose  # أداة اكتشاف وضعيات الجسم
        self.pose = self.mpPose.Pose(
            static_image_mode=self.mode,
            model_complexity=1,
            smooth_landmarks=self.smooth,
            enable_segmentation=False,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )
    # دالة لإيجاد الوضعية ورسمها على الصورة إذا مطلوب
    def findPose(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # تحويل اللون إلى RGB
        self.results = self.pose.process(imgRGB)  # معالجة الصورة لاكتشاف الوضعية
        if self.results.pose_landmarks:  # إذا تم اكتشاف نقاط الجسم
            if draw:
                self.mpDraw.draw_landmarks(img, self.results.pose_landmarks,
                                           self.mpPose.POSE_CONNECTIONS)  # رسم النقاط والخطوط
        return img  # إعادة الصورة بعد الرسم

    # دالة لإيجاد إحداثيات كل نقطة في الجسم
    def findPosition(self, img, draw=True):
        self.lmList = []  # قائمة لتخزين النقاط
        if self.results.pose_landmarks:  # إذا تم اكتشاف نقاط الجسم
            for id, lm in enumerate(self.results.pose_landmarks.landmark):  # لكل نقطة
                h, w, c = img.shape  # معرفة أبعاد الصورة
                # print(id, lm)  # يمكن طباعة النقاط لمراجعتها
                cx, cy = int(lm.x * w), int(lm.y * h)  # تحويل الإحداثيات من نسبية إلى بكسل
                self.lmList.append([id, cx, cy])  # إضافة النقطة للقائمة
                if draw:
                    cv2.circle(img, (cx, cy), 5, (255, 0, 0), cv2.FILLED)  # رسم دائرة صغيرة على النقطة
        return self.lmList  # إعادة قائمة النقاط

    # دالة لحساب زاوية بين ثلاث نقاط (مثلاً مفصل الذراع أو الركبة)
    def findAngle(self, img, p1, p2, p3, draw=True):
        # الحصول على إحداثيات النقاط
        x1, y1 = self.lmList[p1][1:]
        x2, y2 = self.lmList[p2][1:]
        x3, y3 = self.lmList[p3][1:]
        # حساب الزاوية بين النقاط
        angle = math.degrees(math.atan2(y3 - y2, x3 - x2) -
                             math.atan2(y1 - y2, x1 - x2))
        if angle < 0:
            angle += 360  # تعديل الزاوية لتكون موجبة
        # print(angle)  # يمكن طباعة الزاوية لمراجعتها
        # رسم الخطوط والنقاط والزوايا على الصورة
        if draw:
            cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 3)  # خط بين النقطة 1 و 2
            cv2.line(img, (x3, y3), (x2, y2), (255, 255, 255), 3)  # خط بين النقطة 3 و 2
            cv2.circle(img, (x1, y1), 10, (0, 0, 255), cv2.FILLED)  # دائرة للنقطة 1
            cv2.circle(img, (x1, y1), 15, (0, 0, 255), 2)  # حدود للنقطة 1
            cv2.circle(img, (x2, y2), 10, (0, 0, 255), cv2.FILLED)  # دائرة للنقطة 2
            cv2.circle(img, (x2, y2), 15, (0, 0, 255), 2)  # حدود للنقطة 2
            cv2.circle(img, (x3, y3), 10, (0, 0, 255), cv2.FILLED)  # دائرة للنقطة 3
            cv2.circle(img, (x3, y3), 15, (0, 0, 255), 2)  # حدود للنقطة 3
            cv2.putText(img, str(int(angle)), (x2 - 50, y2 + 50),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)  # كتابة قيمة الزاوية على الصورة
        return angle  # إعادة قيمة الزاوية

# دالة رئيسية لتشغيل الفيديو واختبار الكلاس
def main():
    cap = cv2.VideoCapture('PoseVideos/pose1.mp4')  # فتح الفيديو
    pTime = 0  # الوقت السابق لحساب FPS
    detector = poseDetector()  # تهيئة كلاس اكتشاف الوضعيات

    while True:
        success, img = cap.read()  # قراءة الإطار الحالي
        img = detector.findPose(img)  # اكتشاف الوضعية ورسمها
        lmList = detector.findPosition(img, draw=False)  # الحصول على النقاط بدون رسم
        if len(lmList) != 0:
            print(lmList[14])  # طباعة إحداثيات النقطة 14 (مثال)
            cv2.circle(img, (lmList[14][1], lmList[14][2]), 15, (0, 0, 255), cv2.FILLED)  # رسم دائرة على النقطة 14

        cTime = time.time()  # الوقت الحالي
        fps = 1 / (cTime - pTime)  # حساب عدد الإطارات في الثانية
        pTime = cTime  # تحديث الوقت السابق

        cv2.putText(img, str(int(fps)), (70, 50), cv2.FONT_HERSHEY_PLAIN, 3,
                    (255, 0, 0), 3)  # كتابة FPS على الصورة
        cv2.imshow("Image", img)  # عرض الصورة على الشاشة
        cv2.waitKey(1)  # الانتظار لفريم واحد قبل عرض الإطار التالي

if __name__ == "__main__":
    main()  # تشغيل البرنامج
