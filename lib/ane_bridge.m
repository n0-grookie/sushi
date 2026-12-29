#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <dispatch/dispatch.h>
#import <stdint.h>
#import <stdlib.h>
#import <string.h>
#import <stdio.h>
#import <mach/mach_time.h>
#import <pthread.h>
#import <stdatomic.h>
#import <time.h>
#import <sys/time.h>
#import <errno.h>

#define SUSHI_ANE_STATUS_TIMEOUT (-10)
#define SUSHI_ANE_DEFAULT_TIMEOUT_NS (15ULL * NSEC_PER_SEC)

enum {
    PHASE_WAIT_PACK = 0,
    PHASE_RUNNING = 1,
    PHASE_DONE = 2,
    PHASE_TIMED_OUT_PRE = 3,
    PHASE_TIMED_OUT_RUN = 4,
    PHASE_ABORTED = 5,
};

static mach_timebase_info_data_t g_ane_tb = {0, 0};
static pthread_mutex_t g_compile_mu = PTHREAD_MUTEX_INITIALIZER;
static BOOL g_prof_enabled = NO;
static _Atomic uint64_t g_prof_async_fails = 0;
static _Atomic uint64_t g_prof_pairs = 0, g_prof_sum0 = 0, g_prof_sum1 = 0, g_prof_wall = 0;
static _Atomic uint64_t g_prof_singles = 0, g_prof_s_wall = 0;
static _Atomic uint64_t g_test_timeout_ns = 0;

static inline uint64_t ane_now_ns(void) {
    return (g_ane_tb.denom != 0) ? (mach_absolute_time() * g_ane_tb.numer / g_ane_tb.denom) : 0;
}

static uint64_t ane_timeout_ns(void) {
    uint64_t ov = atomic_load_explicit(&g_test_timeout_ns, memory_order_acquire);
    if (ov > 0) return ov;
    const char *env = getenv("SUSHI_M5_ANE_TIMEOUT_MS");
    if (env && env[0]) {
        unsigned long long ms = strtoull(env, NULL, 10);
        if (ms > 0 && ms <= 300000ULL) return ms * NSEC_PER_MSEC;
    }
    return SUSHI_ANE_DEFAULT_TIMEOUT_NS;
}

typedef enum {
    SUSHI_ANE_PROC_CONV_INT8 = 0,
    SUSHI_ANE_PROC_SHARED_MLP_INT8 = 1,
} SushiAneProcKind;

typedef struct {
    int32_t kind;
    int32_t s;
    int32_t k;
    int32_t n;
    const int8_t *w1;
    const uint16_t *s1;
    const int8_t *w2;
    const uint16_t *s2;
    float clamp_scale;
    float boost1;
    int32_t h128_col_offset;
    const uint16_t *inv_c1;
} SushiAneProcSpec;

struct SushiAneOwner;
struct SushiAneSurface;
struct SushiAneBank;
struct SushiAneJob;

static Class g_ane_desc = Nil;
static Class g_ane_inmem = Nil;
static Class g_ane_req = Nil;
static Class g_ane_io = Nil;
static Class g_ane_info = Nil;
static BOOL g_ane_loaded = NO;
static dispatch_queue_t g_ane_queue = nil;
static dispatch_queue_t g_ev_queue = nil;
static MTLSharedEventListener *g_ev_listener = nil;
static _Atomic int32_t g_live_owners = 0;
static _Atomic int32_t g_live_banks = 0;
static _Atomic int32_t g_live_surfaces = 0;
static _Atomic int32_t g_live_ctxs = 0;

// ARC-managed per-surface object: freed automatically once both Zig and all in-flight GCD blocks release it.
@interface SushiAneSurfaceObj : NSObject {
@public
    IOSurfaceRef surf;
    void *ptr;
    size_t alloc_size;
    id ane_obj;
}
@end

@implementation SushiAneSurfaceObj
- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    atomic_fetch_add_explicit(&g_live_surfaces, 1, memory_order_relaxed);
    return self;
}
- (void)dealloc {
    self->ane_obj = nil;
    if (self->surf) {
        CFRelease(self->surf);
        self->surf = NULL;
    }
    atomic_fetch_sub_explicit(&g_live_surfaces, 1, memory_order_relaxed);
}
@end

// ARC-managed per-bank object: unloads _ANEInMemoryModel only after all in-flight GCD blocks release it.
@interface SushiAneBankObj : NSObject {
@public
    id model;
    int32_t proc_count;
}
@end

@implementation SushiAneBankObj
- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    atomic_fetch_add_explicit(&g_live_banks, 1, memory_order_relaxed);
    return self;
}
- (void)dealloc {
    if (self->model) {
        NSError *err = nil;
        ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
            self->model, @selector(unloadWithQoS:error:), 21, &err);
        self->model = nil;
    }
    atomic_fetch_sub_explicit(&g_live_banks, 1, memory_order_relaxed);
}
@end

@class SushiAneOwnerObj;

// Owns all strong references for one pending/in-flight async event op.
// Both the MTLSharedEvent notifyListener block and watchdog timer capture ONLY __weak ctx,
// so removing ctx from owner->pending_ctxs immediately releases owner/banks/surfaces/events
// even if wait_ev (gpu_pack_ev) never fires.
@interface SushiAneAsyncCtx : NSObject {
@public
    SushiAneOwnerObj *owner;
    int32_t slot;
    uint64_t sig_val;
    id<MTLSharedEvent> sig_ev;
    SushiAneSurfaceObj *status_obj;
    SushiAneBankObj *b0;
    int32_t proc0;
    SushiAneSurfaceObj *in0;
    SushiAneSurfaceObj *out0;
    SushiAneBankObj *b1;
    int32_t proc1;
    SushiAneSurfaceObj *in1;
    SushiAneSurfaceObj *out1;
    dispatch_source_t timer;
    BOOL timer_resumed;
    BOOL prof;
    _Atomic int32_t phase;
    int32_t status0;
    int32_t status1;
    uint64_t t_start;
    uint64_t dur0;
    uint64_t dur1;
    int32_t is_pair;
}
@end

@implementation SushiAneAsyncCtx
- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    atomic_fetch_add_explicit(&g_live_ctxs, 1, memory_order_relaxed);
    return self;
}
- (void)dealloc {
    atomic_fetch_sub_explicit(&g_live_ctxs, 1, memory_order_relaxed);
}
@end

// Per-engine refcounted state: isolates poison/failure/active workers per Engine with zero global leakage.
@interface SushiAneOwnerObj : NSObject {
@public
    pthread_mutex_t mu;
    pthread_cond_t cv;
    BOOL sync_init;
    _Atomic int32_t poisoned;
    _Atomic int32_t failed;
    _Atomic int32_t shutting_down;
    _Atomic int32_t active_workers;
    int32_t slot_active_workers[2];
    uint64_t slot_ok_seq[2];
    uint64_t slot_unblock_seq[2];
    uint64_t signaled_seq[2];
    uint64_t completed_seq[2];
    NSMutableSet<SushiAneAsyncCtx *> *pending_ctxs;
}
@end

@implementation SushiAneOwnerObj
- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    atomic_fetch_add_explicit(&g_live_owners, 1, memory_order_relaxed);
    if (pthread_mutex_init(&self->mu, NULL) != 0) return nil;
    if (pthread_cond_init(&self->cv, NULL) != 0) {
        pthread_mutex_destroy(&self->mu);
        return nil;
    }
    self->sync_init = YES;
    atomic_init(&self->poisoned, 0);
    atomic_init(&self->failed, 0);
    atomic_init(&self->shutting_down, 0);
    atomic_init(&self->active_workers, 0);
    self->slot_active_workers[0] = 0;
    self->slot_active_workers[1] = 0;
    self->slot_ok_seq[0] = 0;
    self->slot_ok_seq[1] = 0;
    self->slot_unblock_seq[0] = 0;
    self->slot_unblock_seq[1] = 0;
    self->signaled_seq[0] = 0;
    self->signaled_seq[1] = 0;
    self->completed_seq[0] = 0;
    self->completed_seq[1] = 0;
    self->pending_ctxs = [NSMutableSet set];
    return self;
}
- (void)dealloc {
    self->pending_ctxs = nil;
    if (self->sync_init) {
        pthread_cond_destroy(&self->cv);
        pthread_mutex_destroy(&self->mu);
        self->sync_init = NO;
    }
    atomic_fetch_sub_explicit(&g_live_owners, 1, memory_order_relaxed);
}
@end

struct SushiAneJob {
    void *owner_cf;
    void *group_cf;
    int32_t status0;
    int32_t status1;
    uint64_t t_start;
    uint64_t dur0;
    uint64_t dur1;
    int32_t is_pair;
};

static void ane_init_once(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        mach_timebase_info(&g_ane_tb);
        const char *prof_env = getenv("SUSHI_M5_ANE_PROF");
        g_prof_enabled = (prof_env && prof_env[0] && strcmp(prof_env, "0") != 0) ? YES : NO;
        void *h = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        if (!h) return;
        g_ane_desc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        g_ane_inmem = NSClassFromString(@"_ANEInMemoryModel");
        g_ane_req = NSClassFromString(@"_ANERequest");
        g_ane_io = NSClassFromString(@"_ANEIOSurfaceObject");
        g_ane_info = NSClassFromString(@"_ANEDeviceInfo");
        if (g_ane_desc && g_ane_inmem && g_ane_req && g_ane_io && g_ane_info) {
            g_ane_loaded = YES;
            dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
                DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_USER_INTERACTIVE, 0);
            g_ane_queue = dispatch_queue_create("sushi.ane.eval", attr);
            dispatch_queue_attr_t ev_attr = dispatch_queue_attr_make_with_qos_class(
                DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
            g_ev_queue = dispatch_queue_create("sushi.ane.ev", ev_attr);
            g_ev_listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:g_ev_queue];
        }
    });
}

static void owner_cancel_ctx_timer_locked(SushiAneAsyncCtx *ctx) {
    if (ctx->timer) {
        dispatch_source_t t = ctx->timer;
        ctx->timer = nil;
        dispatch_source_cancel(t);
        if (!ctx->timer_resumed) {
            ctx->timer_resumed = YES;
            dispatch_resume(t);
        }
    }
}

static void owner_wake(SushiAneOwnerObj *owner) {
    pthread_mutex_lock(&owner->mu);
    pthread_cond_broadcast(&owner->cv);
    pthread_mutex_unlock(&owner->mu);
}

// Publishes tear-free 64-bit ok_seq monotonically under owner->mu BEFORE sig_ev advances.
// Never called on eval_err, timeout, or prior-failure cascade so GPU unpack shaders skip partial/invalid output.
static void owner_publish_status_ok_locked(SushiAneOwnerObj *owner, SushiAneAsyncCtx *ctx) {
    int32_t slot = ctx->slot;
    if (slot < 0 || slot > 1) return;
    if (ctx->sig_val <= owner->slot_ok_seq[slot]) return;
    owner->slot_ok_seq[slot] = ctx->sig_val;
    if (ctx->status_obj && ctx->status_obj->ptr && ctx->status_obj->alloc_size >= sizeof(uint64_t)) {
        _Atomic uint64_t *w = (_Atomic uint64_t *)ctx->status_obj->ptr;
        atomic_store_explicit(w, ctx->sig_val, memory_order_release);
    }
}

// Signals sig_ev monotonically when no ANE worker is actively writing out_surf_* on ctx->slot.
// If another worker on the same slot is somehow still active, defers the unblock value until that worker exits.
static void owner_unblock_slot_locked(SushiAneOwnerObj *owner, SushiAneAsyncCtx *ctx) {
    int32_t slot = ctx->slot;
    if (slot < 0 || slot > 1 || !ctx->sig_ev) return;
    if (owner->slot_active_workers[slot] > 0) {
        if (ctx->sig_val > owner->slot_unblock_seq[slot]) {
            owner->slot_unblock_seq[slot] = ctx->sig_val;
        }
        return;
    }
    uint64_t target = ctx->sig_val;
    if (owner->slot_unblock_seq[slot] > target) {
        target = owner->slot_unblock_seq[slot];
    }
    owner->slot_unblock_seq[slot] = 0;
    if (target > owner->signaled_seq[slot]) {
        owner->signaled_seq[slot] = target;
        ctx->sig_ev.signaledValue = target;
    }
}

static void owner_finish_ctx_locked(SushiAneOwnerObj *owner, SushiAneAsyncCtx *ctx, BOOL record_seq, BOOL dec_worker) {
    owner_cancel_ctx_timer_locked(ctx);
    if (record_seq && ctx->slot >= 0 && ctx->slot < 2) {
        BOOL earlier_in_flight = NO;
        for (SushiAneAsyncCtx *other in owner->pending_ctxs) {
            if (other != ctx && other->slot == ctx->slot && other->sig_val < ctx->sig_val) {
                earlier_in_flight = YES;
                break;
            }
        }
        if (!earlier_in_flight && ctx->sig_val > owner->completed_seq[ctx->slot]) {
            owner->completed_seq[ctx->slot] = ctx->sig_val;
        }
    }
    [owner->pending_ctxs removeObject:ctx];
    if (dec_worker) {
        atomic_fetch_sub_explicit(&owner->active_workers, 1, memory_order_release);
    }
    pthread_cond_broadcast(&owner->cv);
}

int32_t sushi_ane_probe_count(void) {
    ane_init_once();
    if (!g_ane_loaded) return 0;
    @autoreleasepool {
        SEL sel_has = @selector(hasANE);
        if (![g_ane_info respondsToSelector:sel_has]) return 0;
        BOOL has = ((BOOL(*)(Class, SEL))objc_msgSend)(g_ane_info, sel_has);
        if (!has) return 0;
        SEL sel_num = @selector(numANEs);
        if ([g_ane_info respondsToSelector:sel_num]) {
            unsigned int n = ((unsigned int(*)(Class, SEL))objc_msgSend)(g_ane_info, sel_num);
            return (int32_t)n;
        }
        return 1;
    }
}

// ── Per-Engine Owner Lifecycle ───────────────────────────────────────────────────────────────────

struct SushiAneOwner *sushi_ane_owner_create(void) {
    ane_init_once();
    @autoreleasepool {
        SushiAneOwnerObj *obj = [[SushiAneOwnerObj alloc] init];
        if (!obj) return NULL;
        return (struct SushiAneOwner *)CFBridgingRetain(obj);
    }
}

void sushi_ane_owner_shutdown(struct SushiAneOwner *owner) {
    if (!owner) return;
    @autoreleasepool {
        SushiAneOwnerObj *obj = (__bridge SushiAneOwnerObj *)(void *)owner;
        pthread_mutex_lock(&obj->mu);
        atomic_store_explicit(&obj->shutting_down, 1, memory_order_release);
        BOOL unhealthy = (atomic_load_explicit(&obj->poisoned, memory_order_acquire) != 0 ||
                          atomic_load_explicit(&obj->failed, memory_order_acquire) != 0);
        NSArray<SushiAneAsyncCtx *> *snapshot = [obj->pending_ctxs allObjects];
        for (SushiAneAsyncCtx *ctx in snapshot) {
            int32_t exp = PHASE_WAIT_PACK;
            if (atomic_compare_exchange_strong_explicit(
                    &ctx->phase, &exp, PHASE_ABORTED, memory_order_acq_rel, memory_order_acquire)) {
                owner_cancel_ctx_timer_locked(ctx);
                if (unhealthy) {
                    owner_unblock_slot_locked(obj, ctx);
                }
                [obj->pending_ctxs removeObject:ctx];
            }
        }
        pthread_cond_broadcast(&obj->cv);
        pthread_mutex_unlock(&obj->mu);
    }
}

void sushi_ane_owner_abort_slot(struct SushiAneOwner *owner, int32_t slot, uint64_t sig_val) {
    if (!owner || slot < 0 || slot > 1) return;
    @autoreleasepool {
        SushiAneOwnerObj *obj = (__bridge SushiAneOwnerObj *)(void *)owner;
        pthread_mutex_lock(&obj->mu);
        SushiAneAsyncCtx *found = nil;
        for (SushiAneAsyncCtx *ctx in obj->pending_ctxs) {
            if (ctx->slot == slot && ctx->sig_val == sig_val) {
                found = ctx;
                break;
            }
        }
        if (found) {
            int32_t exp = PHASE_WAIT_PACK;
            if (atomic_compare_exchange_strong_explicit(
                    &found->phase, &exp, PHASE_ABORTED, memory_order_acq_rel, memory_order_acquire)) {
                owner_cancel_ctx_timer_locked(found);
                [obj->pending_ctxs removeObject:found];
                pthread_cond_broadcast(&obj->cv);
            }
        }
        pthread_mutex_unlock(&obj->mu);
    }
}

int32_t sushi_ane_owner_is_poisoned(struct SushiAneOwner *owner) {
    if (!owner) return 1;
    SushiAneOwnerObj *obj = (__bridge SushiAneOwnerObj *)(void *)owner;
    return atomic_load_explicit(&obj->poisoned, memory_order_acquire);
}

int32_t sushi_ane_owner_has_failed(struct SushiAneOwner *owner) {
    if (!owner) return 1;
    SushiAneOwnerObj *obj = (__bridge SushiAneOwnerObj *)(void *)owner;
    return atomic_load_explicit(&obj->failed, memory_order_acquire);
}

int32_t sushi_ane_owner_active_workers(struct SushiAneOwner *owner) {
    if (!owner) return 0;
    SushiAneOwnerObj *obj = (__bridge SushiAneOwnerObj *)(void *)owner;
    return atomic_load_explicit(&obj->active_workers, memory_order_acquire);
}

static struct timespec abs_deadline_ms(uint64_t timeout_ms) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    uint64_t ns = (uint64_t)tv.tv_usec * 1000ULL + (timeout_ms % 1000ULL) * 1000000ULL;
    struct timespec ts;
    ts.tv_sec = tv.tv_sec + (time_t)(timeout_ms / 1000ULL) + (time_t)(ns / 1000000000ULL);
    ts.tv_nsec = (long)(ns % 1000000000ULL);
    return ts;
}

int32_t sushi_ane_owner_wait_seq(struct SushiAneOwner *owner, int32_t slot, uint64_t sig_val, uint64_t timeout_ms) {
    if (!owner || slot < 0 || slot > 1) return -1;
    SushiAneOwnerObj *obj = (__bridge SushiAneOwnerObj *)(void *)owner;
    struct timespec deadline = abs_deadline_ms(timeout_ms);
    pthread_mutex_lock(&obj->mu);
    int32_t rc = 0;
    while (1) {
        if (atomic_load_explicit(&obj->poisoned, memory_order_acquire) != 0 ||
            atomic_load_explicit(&obj->failed, memory_order_acquire) != 0) {
            rc = -1;
            break;
        }
        if (obj->completed_seq[slot] >= sig_val) {
            rc = 0;
            break;
        }
        int wr = pthread_cond_timedwait(&obj->cv, &obj->mu, &deadline);
        if (wr == ETIMEDOUT) {
            if (atomic_load_explicit(&obj->poisoned, memory_order_acquire) != 0 ||
                atomic_load_explicit(&obj->failed, memory_order_acquire) != 0) {
                rc = -1;
            } else if (obj->completed_seq[slot] >= sig_val) {
                rc = 0;
            } else {
                atomic_store_explicit(&obj->poisoned, 1, memory_order_release);
                atomic_store_explicit(&obj->failed, 1, memory_order_release);
                rc = SUSHI_ANE_STATUS_TIMEOUT;
            }
            break;
        }
    }
    pthread_mutex_unlock(&obj->mu);
    return rc;
}

int32_t sushi_ane_owner_wait_idle(struct SushiAneOwner *owner, uint64_t timeout_ms) {
    if (!owner) return 0;
    SushiAneOwnerObj *obj = (__bridge SushiAneOwnerObj *)(void *)owner;
    struct timespec deadline = abs_deadline_ms(timeout_ms);
    pthread_mutex_lock(&obj->mu);
    int32_t rc = 0;
    while (atomic_load_explicit(&obj->active_workers, memory_order_acquire) > 0) {
        if (pthread_cond_timedwait(&obj->cv, &obj->mu, &deadline) == ETIMEDOUT) {
            rc = (atomic_load_explicit(&obj->active_workers, memory_order_acquire) == 0)
                ? 0 : SUSHI_ANE_STATUS_TIMEOUT;
            break;
        }
    }
    pthread_mutex_unlock(&obj->mu);
    return rc;
}

void sushi_ane_owner_release(struct SushiAneOwner *owner) {
    if (!owner) return;
    @autoreleasepool {
        SushiAneOwnerObj *obj = (__bridge_transfer SushiAneOwnerObj *)(void *)owner;
        (void)obj;
    }
}

void sushi_ane_set_test_timeout_ms(uint64_t timeout_ms) {
    atomic_store_explicit(&g_test_timeout_ns, timeout_ms * NSEC_PER_MSEC, memory_order_release);
}

void sushi_ane_debug_live_counts(int32_t *owners, int32_t *banks, int32_t *surfaces, int32_t *ctxs) {
    if (owners) *owners = atomic_load_explicit(&g_live_owners, memory_order_acquire);
    if (banks) *banks = atomic_load_explicit(&g_live_banks, memory_order_acquire);
    if (surfaces) *surfaces = atomic_load_explicit(&g_live_surfaces, memory_order_acquire);
    if (ctxs) *ctxs = atomic_load_explicit(&g_live_ctxs, memory_order_acquire);
}

// ── Surfaces (ARC-deferred reclamation) ──────────────────────────────────────────────────────────

struct SushiAneSurface *sushi_ane_surface_create(size_t bytes) {
    ane_init_once();
    if (!g_ane_loaded || bytes == 0 || bytes > (SIZE_MAX - 16383u)) return NULL;
    @autoreleasepool {
        size_t aligned = (bytes + 16383u) & ~(size_t)16383u;
        NSDictionary *props = @{
            (id)kIOSurfaceWidth: @(aligned),
            (id)kIOSurfaceHeight: @1,
            (id)kIOSurfaceBytesPerElement: @1,
            (id)kIOSurfaceBytesPerRow: @(aligned),
            (id)kIOSurfaceAllocSize: @(aligned),
            (id)kIOSurfacePixelFormat: @0,
        };
        IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        if (!surf) return NULL;
        void *ptr = IOSurfaceGetBaseAddress(surf);
        size_t actual_alloc = IOSurfaceGetAllocSize(surf);
        size_t actual_bpr = IOSurfaceGetBytesPerRow(surf);
        if (!ptr || actual_alloc < aligned || actual_bpr < aligned ||
            ((uintptr_t)ptr & 16383u) != 0 || (actual_alloc & 16383u) != 0) {
            CFRelease(surf);
            return NULL;
        }
        id ane_obj = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
            g_ane_io, @selector(objectWithIOSurface:), surf);
        if (!ane_obj) {
            CFRelease(surf);
            return NULL;
        }
        SushiAneSurfaceObj *obj = [SushiAneSurfaceObj new];
        if (!obj) {
            CFRelease(surf);
            return NULL;
        }
        obj->surf = surf;
        obj->ptr = ptr;
        obj->alloc_size = actual_alloc;
        obj->ane_obj = ane_obj;
        return (struct SushiAneSurface *)CFBridgingRetain(obj);
    }
}

void *sushi_ane_surface_ptr(struct SushiAneSurface *s) {
    if (!s) return NULL;
    SushiAneSurfaceObj *obj = (__bridge SushiAneSurfaceObj *)(void *)s;
    return obj->ptr;
}

size_t sushi_ane_surface_alloc_size(struct SushiAneSurface *s) {
    if (!s) return 0;
    SushiAneSurfaceObj *obj = (__bridge SushiAneSurfaceObj *)(void *)s;
    return obj->alloc_size;
}

void sushi_ane_surface_free(struct SushiAneSurface *s) {
    if (!s) return;
    @autoreleasepool {
        SushiAneSurfaceObj *obj = (__bridge_transfer SushiAneSurfaceObj *)(void *)s;
        (void)obj;
    }
}

// ── Banks (ARC-deferred unload/reclamation) ──────────────────────────────────────────────────────

static void append_blob_chunk(NSMutableData *d, uint8_t dt, const void *src, size_t nbytes, size_t *out_off) {
    size_t off = d.length;
    *out_off = off;
    uint8_t hdr[64];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = 0xEF;
    hdr[1] = 0xBE;
    hdr[2] = 0xAD;
    hdr[3] = 0xDE;
    hdr[4] = dt;
    *(uint32_t *)(hdr + 8) = (uint32_t)nbytes;
    *(uint64_t *)(hdr + 16) = (uint64_t)(off + 64u);
    [d appendBytes:hdr length:64];
    [d appendBytes:src length:nbytes];
    size_t rem = d.length & 63u;
    if (rem) {
        uint8_t z[64];
        memset(z, 0, 64u - rem);
        [d appendBytes:z length:64u - rem];
    }
}

static inline int8_t sm64_sign_i8(uint64_t k) {
    uint64_t z = k + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return (z & 1ULL) ? -1 : 1;
}

static uint16_t f32_to_f16_bits(float v) {
    __fp16 h = (__fp16)v;
    uint16_t bits = 0;
    memcpy(&bits, &h, 2);
    return bits;
}

struct SushiAneBank *sushi_ane_bank_create(const SushiAneProcSpec *specs, int32_t count) {
    ane_init_once();
    if (!g_ane_loaded || !specs || count <= 0) return NULL;
    @autoreleasepool {
        uint8_t top[64];
        memset(top, 0, sizeof(top));
        top[0] = 1;
        top[4] = 2;
        NSMutableData *wb = [NSMutableData dataWithBytes:top length:64];

        NSMutableString *mil = [NSMutableString stringWithString:
            @"program(1.3)\n"
            "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
            "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
            "{\"coremltools-version\", \"9.0\"}})]\n"
            "{\n"];

        int32_t cached_h = 0;
        int32_t cached_off = -1;
        size_t cached_oh = 0;
        size_t cached_osh = 0;

        for (int32_t p = 0; p < count; p++) {
            const SushiAneProcSpec *sp = &specs[p];
            if (sp->s <= 0 || sp->k <= 0 || sp->n <= 0 || !sp->w1 || !sp->s1) return NULL;

            if (sp->kind == SUSHI_ANE_PROC_CONV_INT8) {
                size_t ow = 0, os = 0;
                append_blob_chunk(wb, 4, sp->w1, (size_t)sp->n * (size_t)sp->k, &ow);
                append_blob_chunk(wb, 1, sp->s1, (size_t)sp->n * 2u, &os);
                [mil appendFormat:
                    @"    func fn%d<ios18>(tensor<fp16, [1, %d, 1, %d]> x%d) {\n"
                    "        string c_pad_type = const()[name = string(\"c_pad_type%d\"), val = string(\"valid\")];\n"
                    "        tensor<int32, [2]> c_strides = const()[name = string(\"c_strides%d\"), val = tensor<int32, [2]>([1, 1])];\n"
                    "        tensor<int32, [4]> c_pad = const()[name = string(\"c_pad%d\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
                    "        tensor<int32, [2]> c_dilations = const()[name = string(\"c_dilations%d\"), val = tensor<int32, [2]>([1, 1])];\n"
                    "        int32 c_groups = const()[name = string(\"c_groups%d\"), val = int32(1)];\n"
                    "        tensor<int8, [%d, %d, 1, 1]> wq = const()[name = string(\"wq%d\"), val = tensor<int8, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
                    "        tensor<fp16, [%d, 1, 1, 1]> sc = const()[name = string(\"sc%d\"), val = tensor<fp16, [%d, 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
                    "        tensor<fp16, [%d, %d, 1, 1]> w = constexpr_blockwise_shift_scale(data = wq, scale = sc)[name = string(\"dq%d\")];\n"
                    "        tensor<fp16, [1, %d, 1, %d]> y%d = conv(dilations = c_dilations, groups = c_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = w, x = x%d)[name = string(\"c%d\")];\n"
                    "    } -> (y%d);\n",
                    p, sp->k, sp->s, p,
                    p, p, p, p, p,
                    sp->n, sp->k, p, sp->n, sp->k, ow,
                    sp->n, p, sp->n, os,
                    sp->n, sp->k, p,
                    sp->n, sp->s, p, p, p,
                    p];
            } else if (sp->kind == SUSHI_ANE_PROC_SHARED_MLP_INT8) {
                if (!sp->w2 || !sp->s2 || (sp->n % 128) != 0) return NULL;
                int32_t D = sp->k;
                int32_t H = sp->n;
                int32_t S = sp->s;
                int32_t G = H / 128;

                size_t ow1 = 0, os1 = 0, ow2 = 0, os2 = 0;
                append_blob_chunk(wb, 4, sp->w1, (size_t)H * (size_t)D, &ow1);
                append_blob_chunk(wb, 1, sp->s1, (size_t)H * 2u, &os1);

                size_t oh = 0, osh = 0;
                if (cached_h == H && cached_off == sp->h128_col_offset) {
                    oh = cached_oh;
                    osh = cached_osh;
                } else {
                    int8_t *h128 = (int8_t *)malloc((size_t)H * 128u);
                    uint16_t *sh = (uint16_t *)malloc((size_t)H * 2u);
                    if (!h128 || !sh) {
                        free(h128);
                        free(sh);
                        return NULL;
                    }
                    uint16_t inv_s128 = f32_to_f16_bits(0.08838834764831845f);
                    for (int32_t g = 0; g < G; g++) {
                        for (int32_t i = 0; i < 128; i++) {
                            sh[g * 128 + i] = inv_s128;
                            int8_t *row = h128 + (size_t)(g * 128 + i) * 128u;
                            for (int32_t j = 0; j < 128; j++) {
                                int par = __builtin_popcount((unsigned)(i & j)) & 1;
                                int8_t sgn = sm64_sign_i8((uint64_t)(sp->h128_col_offset + g * 128 + j));
                                row[j] = par ? (int8_t)(-sgn) : sgn;
                            }
                        }
                    }
                    append_blob_chunk(wb, 4, h128, (size_t)H * 128u, &oh);
                    append_blob_chunk(wb, 1, sh, (size_t)H * 2u, &osh);
                    free(h128);
                    free(sh);
                    cached_h = H;
                    cached_off = sp->h128_col_offset;
                    cached_oh = oh;
                    cached_osh = osh;
                }

                append_blob_chunk(wb, 4, sp->w2, (size_t)D * (size_t)H, &ow2);
                append_blob_chunk(wb, 1, sp->s2, (size_t)D * 2u, &os2);

                double clamp = (sp->clamp_scale > 0.0f) ? (double)sp->clamp_scale : 16.0;
                double boost1 = (sp->boost1 > 0.0f) ? (double)sp->boost1 : 1.0;
                double inv_clamp = 1.0 / (clamp * boost1);
                size_t oic1 = 0;
                if (sp->inv_c1) {
                    append_blob_chunk(wb, 1, sp->inv_c1, (size_t)H * 2u, &oic1);
                }

                NSString *invc_decl = sp->inv_c1
                    ? [NSString stringWithFormat:
                        @"        tensor<fp16, [1, %d, 1, 1]> inv_c = const()[name = string(\"invc%d\"), val = tensor<fp16, [1, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n",
                        H, p, H, oic1]
                    : [NSString stringWithFormat:
                        @"        fp16 inv_c = const()[name = string(\"invc%d\"), val = fp16(%.10g)];\n",
                        p, inv_clamp];

                [mil appendFormat:
                    @"    func fn%d<ios18>(tensor<fp16, [1, %d, 1, %d]> x%d) {\n"
                    "        string c_pad_type = const()[name = string(\"c_pad_type%d\"), val = string(\"valid\")];\n"
                    "        tensor<int32, [2]> c_strides = const()[name = string(\"c_strides%d\"), val = tensor<int32, [2]>([1, 1])];\n"
                    "        tensor<int32, [4]> c_pad = const()[name = string(\"c_pad%d\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
                    "        tensor<int32, [2]> c_dilations = const()[name = string(\"c_dilations%d\"), val = tensor<int32, [2]>([1, 1])];\n"
                    "        int32 c_groups = const()[name = string(\"c_groups%d\"), val = int32(1)];\n"
                    "        int32 h_groups = const()[name = string(\"h_groups%d\"), val = int32(%d)];\n"
                    "        tensor<int8, [%d, %d, 1, 1]> w1q = const()[name = string(\"w1q%d\"), val = tensor<int8, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
                    "        tensor<fp16, [%d, 1, 1, 1]> s1 = const()[name = string(\"s1%d\"), val = tensor<fp16, [%d, 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
                    "        tensor<fp16, [%d, %d, 1, 1]> w1 = constexpr_blockwise_shift_scale(data = w1q, scale = s1)[name = string(\"dq1%d\")];\n"
                    "        tensor<fp16, [1, %d, 1, %d]> h0 = conv(dilations = c_dilations, groups = c_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = w1, x = x%d)[name = string(\"c1%d\")];\n"
                    "%@"
                    "        fp16 c_clamp = const()[name = string(\"cc%d\"), val = fp16(%.6g)];\n"
                    "        fp16 c_mthird = const()[name = string(\"cm3%d\"), val = fp16(-0.3333333333)];\n"
                    "        fp16 c_one = const()[name = string(\"c1v%d\"), val = fp16(1.0)];\n"
                    "        tensor<fp16, [1, %d, 1, %d]> hs = mul(x = h0, y = inv_c)[name = string(\"sc%d\")];\n"
                    "        tensor<fp16, [1, %d, 1, %d]> hu = relu(x = hs)[name = string(\"rl%d\")];\n"
                    "        tensor<fp16, [1, %d, 1, %d]> ht = tanh(x = hu)[name = string(\"th%d\")];\n"
                    "        tensor<fp16, [1, %d, 1, %d]> hu2 = mul(x = hu, y = hu)[name = string(\"u2%d\")];\n"
                    "        tensor<fp16, [1, %d, 1, %d]> h_fac = mul(x = hu2, y = c_mthird)[name = string(\"u3%d\")];\n"
                    "        tensor<fp16, [1, %d, 1, %d]> h_one = add(x = c_one, y = h_fac)[name = string(\"u4%d\")];\n"
                    "        tensor<fp16, [1, %d, 1, %d]> h_lin = mul(x = hu, y = h_one)[name = string(\"u5%d\")];\n"
                    "        tensor<fp16, [1, %d, 1, %d]> hm = maximum(x = ht, y = h_lin)[name = string(\"mx%d\")];\n"
                    "        tensor<fp16, [1, %d, 1, %d]> hr = mul(x = hm, y = c_clamp)[name = string(\"uc%d\")];\n"
                    "        tensor<fp16, [1, %d, 1, %d]> h2 = mul(x = hr, y = hr)[name = string(\"sq%d\")];\n"
                    "        tensor<int8, [%d, 128, 1, 1]> hq = const()[name = string(\"hq%d\"), val = tensor<int8, [%d, 128, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
                    "        tensor<fp16, [%d, 1, 1, 1]> sh = const()[name = string(\"sh%d\"), val = tensor<fp16, [%d, 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
                    "        tensor<fp16, [%d, 128, 1, 1]> wh = constexpr_blockwise_shift_scale(data = hq, scale = sh)[name = string(\"dqh%d\")];\n"
                    "        tensor<fp16, [1, %d, 1, %d]> hrot = conv(dilations = c_dilations, groups = h_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = wh, x = h2)[name = string(\"ch%d\")];\n"
                    "        tensor<int8, [%d, %d, 1, 1]> w2q = const()[name = string(\"w2q%d\"), val = tensor<int8, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
                    "        tensor<fp16, [%d, 1, 1, 1]> s2 = const()[name = string(\"s2%d\"), val = tensor<fp16, [%d, 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
                    "        tensor<fp16, [%d, %d, 1, 1]> w2 = constexpr_blockwise_shift_scale(data = w2q, scale = s2)[name = string(\"dq2%d\")];\n"
                    "        tensor<fp16, [1, %d, 1, %d]> y%d = conv(dilations = c_dilations, groups = c_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = w2, x = hrot)[name = string(\"c2%d\")];\n"
                    "    } -> (y%d);\n",
                    p, D, S, p,
                    p, p, p, p, p, p, G,
                    H, D, p, H, D, ow1,
                    H, p, H, os1,
                    H, D, p,
                    H, S, p, p,
                    invc_decl,
                    p, clamp,
                    p,
                    p,
                    H, S, p,
                    H, S, p,
                    H, S, p,
                    H, S, p,
                    H, S, p,
                    H, S, p,
                    H, S, p,
                    H, S, p,
                    H, S, p,
                    H, S, p,
                    H, p, H, oh,
                    H, p, H, osh,
                    H, p,
                    H, S, p,
                    D, H, p, D, H, ow2,
                    D, p, D, os2,
                    D, H, p,
                    D, S, p, p,
                    p];
            } else {
                return NULL;
            }
        }
        [mil appendString:@"}\n"];

        NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
        NSDictionary *weightsDict = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wb}};
        id desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(
            g_ane_desc, @selector(modelWithMILText:weights:optionsPlist:), milData, weightsDict, nil);
        if (!desc) return NULL;
        id mdl = ((id(*)(Class, SEL, id))objc_msgSend)(
            g_ane_inmem, @selector(inMemoryModelWithDescriptor:), desc);
        if (!mdl) return NULL;

        NSString *hx = ((id(*)(id, SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
        NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
        NSFileManager *fm = [NSFileManager defaultManager];

        pthread_mutex_lock(&g_compile_mu);
        [fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
            withIntermediateDirectories:YES attributes:nil error:nil];
        [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        [wb writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];

        NSError *err = nil;
        BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            mdl, @selector(compileWithQoS:options:error:), 21, @{}, &err);
        if (ok) {
            err = nil;
            ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                mdl, @selector(loadWithQoS:options:error:), 21, @{}, &err);
        }
        [fm removeItemAtPath:td error:nil];
        pthread_mutex_unlock(&g_compile_mu);

        if (!ok) return NULL;

        SushiAneBankObj *obj = [SushiAneBankObj new];
        if (!obj) {
            err = nil;
            ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
                mdl, @selector(unloadWithQoS:error:), 21, &err);
            return NULL;
        }
        obj->model = mdl;
        obj->proc_count = count;
        return (struct SushiAneBank *)CFBridgingRetain(obj);
    }
}

void sushi_ane_bank_free(struct SushiAneBank *bank) {
    if (!bank) return;
    @autoreleasepool {
        SushiAneBankObj *obj = (__bridge_transfer SushiAneBankObj *)(void *)bank;
        (void)obj;
    }
}

// ── Evaluation ───────────────────────────────────────────────────────────────────────────────────

static int32_t ane_eval_one_obj(
    SushiAneBankObj *bank,
    int32_t proc_idx,
    SushiAneSurfaceObj *in_s,
    SushiAneSurfaceObj *out_s
) {
    if (!bank || !bank->model || !in_s || !in_s->ane_obj || !out_s || !out_s->ane_obj) return -1;
    if (proc_idx < 0 || proc_idx >= bank->proc_count) return -2;
    @autoreleasepool {
        NSNumber *idx = @(proc_idx);
        id req = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            g_ane_req,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[in_s->ane_obj], @[idx],
            @[out_s->ane_obj], @[idx],
            nil, nil, idx);
        if (!req) return -3;
        NSError *err = nil;
        BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
            bank->model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, req, &err);
        return ok ? 0 : -4;
    }
}

int32_t sushi_ane_eval_one(
    struct SushiAneBank *bank,
    int32_t proc_idx,
    struct SushiAneSurface *in_s,
    struct SushiAneSurface *out_s
) {
    if (!bank || !in_s || !out_s) return -1;
    return ane_eval_one_obj(
        (__bridge SushiAneBankObj *)(void *)bank,
        proc_idx,
        (__bridge SushiAneSurfaceObj *)(void *)in_s,
        (__bridge SushiAneSurfaceObj *)(void *)out_s);
}

struct SushiAneJob *sushi_ane_eval_async(
    struct SushiAneOwner *owner,
    struct SushiAneBank *bank0,
    int32_t proc0,
    struct SushiAneSurface *in0,
    struct SushiAneSurface *out0,
    struct SushiAneBank *bank1,
    int32_t proc1,
    struct SushiAneSurface *in1,
    struct SushiAneSurface *out1
) {
    if (!g_ane_queue || !owner || !bank0 || !in0 || !out0) return NULL;
    @autoreleasepool {
        SushiAneOwnerObj *owner_obj = (__bridge SushiAneOwnerObj *)(void *)owner;
        SushiAneBankObj *b0_obj = (__bridge SushiAneBankObj *)(void *)bank0;
        SushiAneSurfaceObj *in0_obj = (__bridge SushiAneSurfaceObj *)(void *)in0;
        SushiAneSurfaceObj *out0_obj = (__bridge SushiAneSurfaceObj *)(void *)out0;
        SushiAneBankObj *b1_obj = bank1 ? (__bridge SushiAneBankObj *)(void *)bank1 : nil;
        SushiAneSurfaceObj *in1_obj = in1 ? (__bridge SushiAneSurfaceObj *)(void *)in1 : nil;
        SushiAneSurfaceObj *out1_obj = out1 ? (__bridge SushiAneSurfaceObj *)(void *)out1 : nil;

        struct SushiAneJob *job = (struct SushiAneJob *)calloc(1, sizeof(*job));
        if (!job) return NULL;
        dispatch_group_t grp = dispatch_group_create();
        if (!grp) {
            free(job);
            return NULL;
        }
        int32_t is_pair = (b1_obj && in1_obj && out1_obj) ? 1 : 0;
        int32_t workers = is_pair ? 2 : 1;

        // Hold owner->mu across state check and active_workers++ so shutdown()+wait_idle() cannot race.
        pthread_mutex_lock(&owner_obj->mu);
        if (atomic_load_explicit(&owner_obj->poisoned, memory_order_acquire) != 0 ||
            atomic_load_explicit(&owner_obj->failed, memory_order_acquire) != 0 ||
            atomic_load_explicit(&owner_obj->shutting_down, memory_order_acquire) != 0) {
            pthread_mutex_unlock(&owner_obj->mu);
            free(job);
            return NULL;
        }
        atomic_fetch_add_explicit(&owner_obj->active_workers, workers, memory_order_acq_rel);
        pthread_mutex_unlock(&owner_obj->mu);

        job->owner_cf = (void *)CFBridgingRetain(owner_obj);
        job->group_cf = (void *)CFBridgingRetain(grp);
        job->status0 = 0;
        job->status1 = 0;
        BOOL prof = g_prof_enabled;
        job->t_start = prof ? ane_now_ns() : 0;
        job->is_pair = is_pair;

        dispatch_group_async(grp, g_ane_queue, ^{
            uint64_t t0 = prof ? ane_now_ns() : 0;
            job->status0 = ane_eval_one_obj(b0_obj, proc0, in0_obj, out0_obj);
            if (prof) job->dur0 = ane_now_ns() - t0;
            pthread_mutex_lock(&owner_obj->mu);
            if (atomic_fetch_sub_explicit(&owner_obj->active_workers, 1, memory_order_acq_rel) == 1) {
                pthread_cond_broadcast(&owner_obj->cv);
            }
            pthread_mutex_unlock(&owner_obj->mu);
        });
        if (job->is_pair) {
            dispatch_group_async(grp, g_ane_queue, ^{
                uint64_t t0 = prof ? ane_now_ns() : 0;
                job->status1 = ane_eval_one_obj(b1_obj, proc1, in1_obj, out1_obj);
                if (prof) job->dur1 = ane_now_ns() - t0;
                pthread_mutex_lock(&owner_obj->mu);
                if (atomic_fetch_sub_explicit(&owner_obj->active_workers, 1, memory_order_acq_rel) == 1) {
                    pthread_cond_broadcast(&owner_obj->cv);
                }
                pthread_mutex_unlock(&owner_obj->mu);
            });
        }
        return job;
    }
}

int32_t sushi_ane_job_wait(struct SushiAneJob *job) {
    if (!job || !job->group_cf || !job->owner_cf) return -1;
    @autoreleasepool {
        SushiAneOwnerObj *owner_obj = (__bridge SushiAneOwnerObj *)job->owner_cf;
        dispatch_group_t grp = (__bridge dispatch_group_t)job->group_cf;
        long timed_out = dispatch_group_wait(grp, dispatch_time(DISPATCH_TIME_NOW, (int64_t)ane_timeout_ns()));
        if (timed_out != 0) {
            atomic_store_explicit(&owner_obj->poisoned, 1, memory_order_release);
            atomic_store_explicit(&owner_obj->failed, 1, memory_order_release);
            owner_wake(owner_obj);
            dispatch_group_notify(grp, g_ane_queue, ^{
                dispatch_group_t owned_grp = CFBridgingRelease(job->group_cf);
                SushiAneOwnerObj *owned_owner = CFBridgingRelease(job->owner_cf);
                (void)owned_grp;
                (void)owned_owner;
                job->group_cf = NULL;
                job->owner_cf = NULL;
                free(job);
            });
            return SUSHI_ANE_STATUS_TIMEOUT;
        }
        if (g_prof_enabled) {
            uint64_t wall = ane_now_ns() - job->t_start;
            if (job->is_pair) {
                atomic_fetch_add_explicit(&g_prof_pairs, 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&g_prof_sum0, job->dur0, memory_order_relaxed);
                atomic_fetch_add_explicit(&g_prof_sum1, job->dur1, memory_order_relaxed);
                atomic_fetch_add_explicit(&g_prof_wall, wall, memory_order_relaxed);
            } else {
                atomic_fetch_add_explicit(&g_prof_singles, 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&g_prof_s_wall, wall, memory_order_relaxed);
            }
        }
        int32_t rc = (job->status0 != 0) ? job->status0 : job->status1;
        if (rc != 0) {
            atomic_store_explicit(&owner_obj->failed, 1, memory_order_release);
            owner_wake(owner_obj);
        }
        dispatch_group_t owned_grp = CFBridgingRelease(job->group_cf);
        SushiAneOwnerObj *owned_owner = CFBridgingRelease(job->owner_cf);
        (void)owned_grp;
        (void)owned_owner;
        job->group_cf = NULL;
        job->owner_cf = NULL;
        free(job);
        return rc;
    }
}

// Fully event-driven async GPU->ANE->GPU handoff (zero CPU sync/wait on the hot path):
// 1. Arms a cancellable watchdog AT REGISTRATION (covers both missing gpu_pack_ev and ANE hangs).
// 2. Moves all strong refs into SushiAneAsyncCtx; notifyListener & timer capture ONLY __weak ctx so
//    sushi_ane_owner_abort_slot releases owner/banks/surfaces immediately even if pack_ev never fires.
// 3. Terminal async protocol:
//    - Normal OK completion publishes 64-bit ok_seq into status_obj BEFORE advancing sig_ev.
//    - eval_err, pre-wait timeout (when no workers are active on slot), and prior-failure cascades do
//      NOT publish ok_seq, then unblock sig_ev so GPU waitForEvent never strands and unpack shaders
//      exit immediately on status mismatch while finishChunk() fails closed on CPU.
//    - In-worker timeout never signals sig_ev early while ANE workers still touch out_surf_*.
int32_t sushi_ane_eval_on_event(
    struct SushiAneOwner *owner,
    int32_t slot,
    void *wait_ev_raw,
    uint64_t wait_val,
    void *sig_ev_raw,
    uint64_t sig_val,
    struct SushiAneSurface *status_surf,
    struct SushiAneBank *bank0,
    int32_t proc0,
    struct SushiAneSurface *in0,
    struct SushiAneSurface *out0,
    struct SushiAneBank *bank1,
    int32_t proc1,
    struct SushiAneSurface *in1,
    struct SushiAneSurface *out1
) {
    if (!g_ane_queue || !g_ev_listener || !owner || slot < 0 || slot > 1 ||
        !wait_ev_raw || !sig_ev_raw || !bank0 || !in0 || !out0) {
        return -1;
    }
    @autoreleasepool {
        SushiAneOwnerObj *owner_obj = (__bridge SushiAneOwnerObj *)(void *)owner;
        if (atomic_load_explicit(&owner_obj->poisoned, memory_order_acquire) != 0 ||
            atomic_load_explicit(&owner_obj->failed, memory_order_acquire) != 0 ||
            atomic_load_explicit(&owner_obj->shutting_down, memory_order_acquire) != 0) {
            return -2;
        }
        id<MTLSharedEvent> wait_ev = (__bridge id<MTLSharedEvent>)wait_ev_raw;
        id<MTLSharedEvent> sig_ev = (__bridge id<MTLSharedEvent>)sig_ev_raw;
        SushiAneSurfaceObj *status_obj = status_surf ? (__bridge SushiAneSurfaceObj *)(void *)status_surf : nil;
        SushiAneBankObj *b0_obj = (__bridge SushiAneBankObj *)(void *)bank0;
        SushiAneSurfaceObj *in0_obj = (__bridge SushiAneSurfaceObj *)(void *)in0;
        SushiAneSurfaceObj *out0_obj = (__bridge SushiAneSurfaceObj *)(void *)out0;
        SushiAneBankObj *b1_obj = bank1 ? (__bridge SushiAneBankObj *)(void *)bank1 : nil;
        SushiAneSurfaceObj *in1_obj = in1 ? (__bridge SushiAneSurfaceObj *)(void *)in1 : nil;
        SushiAneSurfaceObj *out1_obj = out1 ? (__bridge SushiAneSurfaceObj *)(void *)out1 : nil;

        BOOL prof = g_prof_enabled;
        int32_t is_pair = (b1_obj && in1_obj && out1_obj) ? 1 : 0;
        uint64_t timeout_ns = ane_timeout_ns();

        SushiAneAsyncCtx *ctx = [SushiAneAsyncCtx new];
        if (!ctx) return -3;
        ctx->owner = owner_obj;
        ctx->slot = slot;
        ctx->sig_val = sig_val;
        ctx->sig_ev = sig_ev;
        ctx->status_obj = status_obj;
        ctx->b0 = b0_obj;
        ctx->proc0 = proc0;
        ctx->in0 = in0_obj;
        ctx->out0 = out0_obj;
        ctx->b1 = b1_obj;
        ctx->proc1 = proc1;
        ctx->in1 = in1_obj;
        ctx->out1 = out1_obj;
        ctx->timer = nil;
        ctx->timer_resumed = NO;
        ctx->prof = prof;
        atomic_init(&ctx->phase, PHASE_WAIT_PACK);
        ctx->status0 = 0;
        ctx->status1 = 0;
        ctx->t_start = 0;
        ctx->dur0 = 0;
        ctx->dur1 = 0;
        ctx->is_pair = is_pair;

        // Arm watchdog BEFORE registering listener so missing gpu_pack_ev cannot hang forever.
        dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, g_ane_queue);
        if (!timer) return -4;
        ctx->timer = timer;
        __weak SushiAneAsyncCtx *weak_timer_ctx = ctx;
        dispatch_source_set_timer(
            timer,
            dispatch_time(DISPATCH_TIME_NOW, (int64_t)timeout_ns),
            DISPATCH_TIME_FOREVER,
            5 * NSEC_PER_MSEC);
        dispatch_source_set_event_handler(timer, ^{
            SushiAneAsyncCtx *tctx = weak_timer_ctx;
            if (!tctx) return;
            SushiAneOwnerObj *ow = tctx->owner;
            int32_t exp = PHASE_WAIT_PACK;
            if (atomic_compare_exchange_strong_explicit(
                    &tctx->phase, &exp, PHASE_TIMED_OUT_PRE, memory_order_acq_rel, memory_order_acquire)) {
                // gpu_pack_ev never arrived (no workers started): poison/fail owner, leave status_obj
                // unupdated (so GPU unpack skips), and unblock sig_ev once if no worker is active on slot.
                atomic_store_explicit(&ow->poisoned, 1, memory_order_release);
                atomic_store_explicit(&ow->failed, 1, memory_order_release);
                atomic_fetch_add_explicit(&g_prof_async_fails, 1, memory_order_relaxed);
                pthread_mutex_lock(&ow->mu);
                owner_unblock_slot_locked(ow, tctx);
                owner_finish_ctx_locked(ow, tctx, NO, NO);
                pthread_mutex_unlock(&ow->mu);
                return;
            }
            exp = PHASE_RUNNING;
            if (atomic_compare_exchange_strong_explicit(
                    &tctx->phase, &exp, PHASE_TIMED_OUT_RUN, memory_order_acq_rel, memory_order_acquire)) {
                // Workers are STILL executing on out_surf_*: poison/fail owner and wake CPU waiters,
                // but NEVER signal sig_ev while workers are still writing out_surf_*!
                atomic_store_explicit(&ow->poisoned, 1, memory_order_release);
                atomic_store_explicit(&ow->failed, 1, memory_order_release);
                atomic_fetch_add_explicit(&g_prof_async_fails, 1, memory_order_relaxed);
                pthread_mutex_lock(&ow->mu);
                owner_cancel_ctx_timer_locked(tctx);
                pthread_cond_broadcast(&ow->cv);
                pthread_mutex_unlock(&ow->mu);
            }
        });

        pthread_mutex_lock(&owner_obj->mu);
        if (atomic_load_explicit(&owner_obj->poisoned, memory_order_acquire) != 0 ||
            atomic_load_explicit(&owner_obj->failed, memory_order_acquire) != 0 ||
            atomic_load_explicit(&owner_obj->shutting_down, memory_order_acquire) != 0) {
            // Balanced cancel + resume on suspended timer before returning.
            owner_cancel_ctx_timer_locked(ctx);
            pthread_mutex_unlock(&owner_obj->mu);
            return -2;
        }
        [owner_obj->pending_ctxs addObject:ctx];
        ctx->timer_resumed = YES;
        dispatch_resume(timer);
        pthread_mutex_unlock(&owner_obj->mu);

        // Capture ONLY __weak ctx in notifyListener so abort_slot releases all strong refs immediately.
        __weak SushiAneAsyncCtx *weak_ev_ctx = ctx;
        [wait_ev notifyListener:g_ev_listener atValue:wait_val block:^(id<MTLSharedEvent> ev, uint64_t val) {
            (void)ev;
            (void)val;
            SushiAneAsyncCtx *lctx = weak_ev_ctx;
            if (!lctx) return;

            int32_t exp = PHASE_WAIT_PACK;
            if (!atomic_compare_exchange_strong_explicit(
                    &lctx->phase, &exp, PHASE_RUNNING, memory_order_acq_rel, memory_order_acquire)) {
                // Already timed out pre-wait, aborted, or shut down: never launch workers.
                return;
            }

            SushiAneOwnerObj *ow = lctx->owner;
            dispatch_group_t grp = dispatch_group_create();

            // Hold ow->mu across final state recheck AND active_workers++/slot_active_workers++
            // so shutdown()+wait_idle() cannot race late worker registration.
            pthread_mutex_lock(&ow->mu);
            BOOL unhealthy = (atomic_load_explicit(&ow->poisoned, memory_order_acquire) != 0 ||
                              atomic_load_explicit(&ow->failed, memory_order_acquire) != 0 ||
                              atomic_load_explicit(&ow->shutting_down, memory_order_acquire) != 0);
            BOOL overlap = (ow->slot_active_workers[lctx->slot] > 0);
            if (unhealthy || overlap || !grp) {
                atomic_store_explicit(&ow->failed, 1, memory_order_release);
                if (overlap || !grp) {
                    atomic_fetch_add_explicit(&g_prof_async_fails, 1, memory_order_relaxed);
                }
                atomic_store_explicit(&lctx->phase, PHASE_DONE, memory_order_release);
                // Do NOT publish status_ok; unblock sig_ev safely (deferred if overlap) so GPU unpack skips.
                owner_unblock_slot_locked(ow, lctx);
                owner_finish_ctx_locked(ow, lctx, NO, NO);
                pthread_mutex_unlock(&ow->mu);
                return;
            }
            atomic_fetch_add_explicit(&ow->active_workers, 1, memory_order_acq_rel);
            ow->slot_active_workers[lctx->slot] += 1;
            pthread_mutex_unlock(&ow->mu);

            lctx->t_start = lctx->prof ? ane_now_ns() : 0;

            dispatch_group_async(grp, g_ane_queue, ^{
                uint64_t t0 = lctx->prof ? ane_now_ns() : 0;
                lctx->status0 = ane_eval_one_obj(lctx->b0, lctx->proc0, lctx->in0, lctx->out0);
                if (lctx->prof) lctx->dur0 = ane_now_ns() - t0;
            });
            if (lctx->is_pair) {
                dispatch_group_async(grp, g_ane_queue, ^{
                    uint64_t t0 = lctx->prof ? ane_now_ns() : 0;
                    lctx->status1 = ane_eval_one_obj(lctx->b1, lctx->proc1, lctx->in1, lctx->out1);
                    if (lctx->prof) lctx->dur1 = ane_now_ns() - t0;
                });
            }

            dispatch_group_notify(grp, g_ane_queue, ^{
                if (lctx->prof) {
                    uint64_t wall = ane_now_ns() - lctx->t_start;
                    if (lctx->is_pair) {
                        atomic_fetch_add_explicit(&g_prof_pairs, 1, memory_order_relaxed);
                        atomic_fetch_add_explicit(&g_prof_sum0, lctx->dur0, memory_order_relaxed);
                        atomic_fetch_add_explicit(&g_prof_sum1, lctx->dur1, memory_order_relaxed);
                        atomic_fetch_add_explicit(&g_prof_wall, wall, memory_order_relaxed);
                    } else {
                        atomic_fetch_add_explicit(&g_prof_singles, 1, memory_order_relaxed);
                        atomic_fetch_add_explicit(&g_prof_s_wall, wall, memory_order_relaxed);
                    }
                }
                int32_t prev_phase = atomic_exchange_explicit(&lctx->phase, PHASE_DONE, memory_order_acq_rel);
                BOOL eval_err = (lctx->status0 != 0 || lctx->status1 != 0);
                if (eval_err) {
                    atomic_store_explicit(&ow->failed, 1, memory_order_release);
                    atomic_fetch_add_explicit(&g_prof_async_fails, 1, memory_order_relaxed);
                }
                BOOL ok = (!eval_err && prev_phase == PHASE_RUNNING);
                pthread_mutex_lock(&ow->mu);
                if (ok) {
                    // Publish tear-free 64-bit ok_seq monotonically under ow->mu BEFORE advancing sig_ev.
                    owner_publish_status_ok_locked(ow, lctx);
                }
                ow->slot_active_workers[lctx->slot] -= 1;
                // All workers on lctx->slot have finished touching out_surf_*; safely advance sig_ev.
                owner_unblock_slot_locked(ow, lctx);
                owner_finish_ctx_locked(ow, lctx, ok, YES);
                pthread_mutex_unlock(&ow->mu);
            });
        }];
        return 0;
    }
}

void sushi_ane_prof_dump_and_reset(void) {
    uint64_t singles = atomic_exchange_explicit(&g_prof_singles, 0, memory_order_relaxed);
    uint64_t s_wall = atomic_exchange_explicit(&g_prof_s_wall, 0, memory_order_relaxed);
    uint64_t pairs = atomic_exchange_explicit(&g_prof_pairs, 0, memory_order_relaxed);
    uint64_t sum0 = atomic_exchange_explicit(&g_prof_sum0, 0, memory_order_relaxed);
    uint64_t sum1 = atomic_exchange_explicit(&g_prof_sum1, 0, memory_order_relaxed);
    uint64_t wall = atomic_exchange_explicit(&g_prof_wall, 0, memory_order_relaxed);
    fprintf(stderr, "[ane-bridge-prof] singles=%llu wall=%.1fms | pairs=%llu dur0=%.1fms dur1=%.1fms wall=%.1fms (ratio=%.2fx) async_fails=%llu\n",
            (unsigned long long)singles, (double)s_wall / 1e6,
            (unsigned long long)pairs, (double)sum0 / 1e6, (double)sum1 / 1e6,
            (double)wall / 1e6,
            wall ? (double)(sum0 + sum1) / (double)wall : 0.0,
            (unsigned long long)atomic_exchange_explicit(&g_prof_async_fails, 0, memory_order_relaxed));
}
