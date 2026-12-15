#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <CoreFoundation/CoreFoundation.h>
#include <math.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NUM_AUDIO_BUFFERS 6
#define BUFFER_DURATION_MS 20

typedef struct NativeAudioSession {
    atomic_int refcount;
    atomic_int reenqueue;
    atomic_int accepting;
    atomic_int stopped;
    atomic_uint_fast32_t latest_rms_bits;

    AudioQueueRef queue;
    AudioQueueBufferRef buffers[NUM_AUDIO_BUFFERS];

    os_unfair_lock buf_lock;
    float *samples;
    size_t sample_count;
    size_t max_samples;
    double sample_rate;
} NativeAudioSession;

int native_audio_stop_queue(void *handle);

static void audio_input_callback(
    void *inUserData,
    AudioQueueRef inAQ,
    AudioQueueBufferRef inBuffer,
    const AudioTimeStamp *inStartTime,
    UInt32 inNumPackets,
    const AudioStreamPacketDescription *inPacketDesc
) {
    (void)inStartTime;
    (void)inNumPackets;
    (void)inPacketDesc;

    NativeAudioSession *s = (NativeAudioSession *)inUserData;
    if (!s || !atomic_load_explicit(&s->accepting, memory_order_acquire)) {
        return;
    }

    UInt32 byte_size = inBuffer->mAudioDataByteSize;
    size_t n_samples = byte_size / sizeof(float);
    if (n_samples > 0 && inBuffer->mAudioData != NULL) {
        const float *pcm = (const float *)inBuffer->mAudioData;
        double sum_sq = 0.0;
        for (size_t i = 0; i < n_samples; ++i) {
            double v = (double)pcm[i];
            sum_sq += v * v;
        }
        float rms = (float)sqrt(sum_sq / (double)n_samples);
        if (!isfinite(rms)) {
            rms = 0.0f;
        }
        uint32_t bits = 0;
        memcpy(&bits, &rms, sizeof(bits));
        if (atomic_load_explicit(&s->reenqueue, memory_order_acquire)) {
            atomic_store_explicit(&s->latest_rms_bits, bits, memory_order_relaxed);
        }

        /* Pre-allocated buffer: zero heap allocation inside realtime callback. */
        os_unfair_lock_lock(&s->buf_lock);
        if (atomic_load_explicit(&s->accepting, memory_order_acquire) &&
            s->samples != NULL &&
            s->sample_count < s->max_samples) {
            size_t avail = s->max_samples - s->sample_count;
            size_t to_copy = n_samples < avail ? n_samples : avail;
            if (to_copy > 0) {
                memcpy(s->samples + s->sample_count, pcm, to_copy * sizeof(float));
                s->sample_count += to_copy;
            }
        }
        os_unfair_lock_unlock(&s->buf_lock);
    }

    if (atomic_load_explicit(&s->reenqueue, memory_order_acquire)) {
        OSStatus enq_err = AudioQueueEnqueueBuffer(inAQ, inBuffer, 0, NULL);
        if (enq_err != noErr) {
            atomic_store_explicit(&s->latest_rms_bits, 0, memory_order_relaxed);
        }
    }
}

void native_audio_retain(void *handle) {
    NativeAudioSession *s = (NativeAudioSession *)handle;
    if (!s) {
        return;
    }
    atomic_fetch_add_explicit(&s->refcount, 1, memory_order_relaxed);
}

void native_audio_release(void *handle) {
    NativeAudioSession *s = (NativeAudioSession *)handle;
    if (!s) {
        return;
    }
    if (atomic_fetch_sub_explicit(&s->refcount, 1, memory_order_acq_rel) == 1) {
        /* Guard against UAF if caller releases handle without prior stop_queue. */
        if (atomic_load_explicit(&s->stopped, memory_order_acquire) == 0 && s->queue != NULL) {
            atomic_store_explicit(&s->accepting, 0, memory_order_release);
            native_audio_stop_queue(s);
        }
        if (s->samples != NULL) {
            free(s->samples);
            s->samples = NULL;
        }
        free(s);
    }
}

void *native_audio_start(double sample_rate, int max_seconds, int *out_err) {
    if (out_err) {
        *out_err = 0;
    }
    if (!(sample_rate >= 8000.0 && sample_rate <= 192000.0)) {
        sample_rate = 16000.0;
    }
    if (max_seconds < 5) {
        max_seconds = 5;
    }
    if (max_seconds > 600) {
        max_seconds = 600;
    }

    NativeAudioSession *s = (NativeAudioSession *)calloc(1, sizeof(NativeAudioSession));
    if (!s) {
        if (out_err) {
            *out_err = -108; /* memFullErr */
        }
        return NULL;
    }

    atomic_init(&s->refcount, 1);
    atomic_init(&s->reenqueue, 1);
    atomic_init(&s->accepting, 1);
    atomic_init(&s->stopped, 0);
    atomic_init(&s->latest_rms_bits, 0);
    s->buf_lock = OS_UNFAIR_LOCK_INIT;
    s->sample_rate = sample_rate;
    /* Reserve extra 5 seconds of headroom so realtime callback never reallocs. */
    s->max_samples = (size_t)(sample_rate * (double)(max_seconds + 5));
    s->samples = (float *)malloc(s->max_samples * sizeof(float));
    if (!s->samples) {
        free(s);
        if (out_err) {
            *out_err = -108;
        }
        return NULL;
    }

    AudioStreamBasicDescription fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.mSampleRate = sample_rate;
    fmt.mFormatID = kAudioFormatLinearPCM;
    fmt.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    fmt.mFramesPerPacket = 1;
    fmt.mChannelsPerFrame = 1;
    fmt.mBitsPerChannel = 32;
    fmt.mBytesPerFrame = sizeof(float);
    fmt.mBytesPerPacket = sizeof(float);

    /* NULL run loop -> AudioToolbox uses its internal dedicated thread. */
    OSStatus err = AudioQueueNewInput(&fmt, audio_input_callback, s, NULL, NULL, 0, &s->queue);
    if (err != noErr || s->queue == NULL) {
        goto fail;
    }

    UInt32 frames_per_buf = (UInt32)((sample_rate * (double)BUFFER_DURATION_MS) / 1000.0);
    if (frames_per_buf < 256) {
        frames_per_buf = 256;
    }
    UInt32 buf_bytes = frames_per_buf * (UInt32)sizeof(float);

    for (int i = 0; i < NUM_AUDIO_BUFFERS; ++i) {
        err = AudioQueueAllocateBuffer(s->queue, buf_bytes, &s->buffers[i]);
        if (err != noErr) {
            goto fail;
        }
        err = AudioQueueEnqueueBuffer(s->queue, s->buffers[i], 0, NULL);
        if (err != noErr) {
            goto fail;
        }
    }

    err = AudioQueueStart(s->queue, NULL);
    if (err != noErr) {
        goto fail;
    }

    return (void *)s;

fail:
    /* Must disable reenqueue & accepting BEFORE AudioQueueDispose so flushed callbacks never re-enqueue. */
    atomic_store_explicit(&s->reenqueue, 0, memory_order_release);
    atomic_store_explicit(&s->accepting, 0, memory_order_release);
    atomic_store_explicit(&s->stopped, 1, memory_order_release);
    if (s->queue != NULL) {
        AudioQueueRef q = s->queue;
        s->queue = NULL;
        AudioQueueDispose(q, true);
    }
    if (out_err) {
        *out_err = (int)(err != noErr ? err : -1);
    }
    native_audio_release(s);
    return NULL;
}

float native_audio_get_rms(void *handle) {
    NativeAudioSession *s = (NativeAudioSession *)handle;
    if (!s) {
        return 0.0f;
    }
    uint32_t bits = atomic_load_explicit(&s->latest_rms_bits, memory_order_relaxed);
    float rms = 0.0f;
    memcpy(&rms, &bits, sizeof(rms));
    return isfinite(rms) ? rms : 0.0f;
}

void native_audio_begin_stop(void *handle) {
    NativeAudioSession *s = (NativeAudioSession *)handle;
    if (!s) {
        return;
    }
    /* Stop re-enqueuing immediately while still allowing final flushed tail buffer to be saved. */
    atomic_store_explicit(&s->reenqueue, 0, memory_order_release);
    atomic_store_explicit(&s->latest_rms_bits, 0, memory_order_relaxed);
}

void native_audio_finish_stop(void *handle) {
    NativeAudioSession *s = (NativeAudioSession *)handle;
    if (!s) {
        return;
    }
    atomic_store_explicit(&s->reenqueue, 0, memory_order_release);
    atomic_store_explicit(&s->accepting, 0, memory_order_release);
    atomic_store_explicit(&s->latest_rms_bits, 0, memory_order_relaxed);
}

int native_audio_stop_queue(void *handle) {
    NativeAudioSession *s = (NativeAudioSession *)handle;
    if (!s) {
        return 0;
    }
    native_audio_begin_stop(s);
    if (atomic_exchange_explicit(&s->stopped, 1, memory_order_acq_rel) != 0) {
        return 0;
    }

    AudioQueueRef q = s->queue;
    s->queue = NULL;
    if (q == NULL) {
        return 0;
    }

    /* Strictly outside buf_lock: immediate stop + dispose avoids AB-BA deadlock. */
    OSStatus stop_err = AudioQueueStop(q, true);
    OSStatus disp_err = AudioQueueDispose(q, true);
    atomic_store_explicit(&s->accepting, 0, memory_order_release);
    return (int)(stop_err != noErr ? stop_err : disp_err);
}

size_t native_audio_get_sample_count(void *handle) {
    NativeAudioSession *s = (NativeAudioSession *)handle;
    if (!s) {
        return 0;
    }
    os_unfair_lock_lock(&s->buf_lock);
    size_t count = s->sample_count;
    os_unfair_lock_unlock(&s->buf_lock);
    return count;
}

size_t native_audio_copy_samples(void *handle, float *dst, size_t max_samples) {
    NativeAudioSession *s = (NativeAudioSession *)handle;
    if (!s) {
        return 0;
    }
    if (dst != NULL && max_samples == 0) {
        return 0;
    }
    os_unfair_lock_lock(&s->buf_lock);
    size_t count = s->sample_count;
    if (dst != NULL && count > 0 && s->samples != NULL) {
        size_t to_copy = count < max_samples ? count : max_samples;
        memcpy(dst, s->samples, to_copy * sizeof(float));
        os_unfair_lock_unlock(&s->buf_lock);
        return to_copy;
    }
    os_unfair_lock_unlock(&s->buf_lock);
    return count;
}

size_t native_audio_copy_tail_samples(void *handle, float *dst, size_t max_tail_samples) {
    NativeAudioSession *s = (NativeAudioSession *)handle;
    if (!s || dst == NULL || max_tail_samples == 0) {
        return 0;
    }
    os_unfair_lock_lock(&s->buf_lock);
    size_t count = s->sample_count;
    if (count == 0 || s->samples == NULL) {
        os_unfair_lock_unlock(&s->buf_lock);
        return 0;
    }
    size_t to_copy = count < max_tail_samples ? count : max_tail_samples;
    size_t start_idx = count - to_copy;
    memcpy(dst, s->samples + start_idx, to_copy * sizeof(float));
    os_unfair_lock_unlock(&s->buf_lock);
    return to_copy;
}

int native_audio_get_default_input_device_name(char *buf, size_t buf_size) {
    if (!buf || buf_size == 0) {
        return -1;
    }
    buf[0] = '\0';

    AudioDeviceID device_id = kAudioObjectUnknown;
    UInt32 data_size = sizeof(device_id);
    AudioObjectPropertyAddress addr = {
        kAudioHardwarePropertyDefaultInputDevice,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    OSStatus err = AudioObjectGetPropertyData(
        kAudioObjectSystemObject,
        &addr,
        0,
        NULL,
        &data_size,
        &device_id
    );
    if (err != noErr || device_id == kAudioObjectUnknown) {
        return (int)(err != noErr ? err : -1);
    }

    CFStringRef name_ref = NULL;
    data_size = sizeof(name_ref);
    AudioObjectPropertyAddress name_addr = {
        kAudioObjectPropertyName,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    err = AudioObjectGetPropertyData(
        device_id,
        &name_addr,
        0,
        NULL,
        &data_size,
        &name_ref
    );
    if (err != noErr || name_ref == NULL) {
        return (int)(err != noErr ? err : -1);
    }

    Boolean ok = CFStringGetCString(name_ref, buf, (CFIndex)buf_size, kCFStringEncodingUTF8);
    CFRelease(name_ref);
    if (!ok) {
        buf[0] = '\0';
        return -2;
    }
    return 0;
}
