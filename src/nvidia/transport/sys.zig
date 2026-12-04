//! Raw system calls used by the kernel transport. Linux uses the std wrappers.
//! Darwin uses the darwin module, which issues the syscall instruction directly.

const std = @import("std");
const builtin = @import("builtin");

pub const fd_t = i32;
pub const Error = error{SysFailed};

const impl = switch (builtin.target.os.tag) {
    .linux => LinuxImpl,
    .macos => DarwinImpl,
    else => @compileError("kernel transport supports linux and macos only"),
};

pub fn open(path: [*:0]const u8) Error!fd_t {
    return impl.open(path);
}

pub fn close(fd: fd_t) void {
    impl.close(fd);
}

pub fn ioctl(fd: fd_t, request: u32, arg: usize) Error!void {
    return impl.ioctl(fd, request, arg);
}

pub fn mmapShared(fd: fd_t, length: usize) Error![*]u8 {
    return impl.mmapShared(fd, length);
}

pub fn munmap(address: [*]u8, length: usize) void {
    impl.munmap(address, length);
}

pub fn sleepNs(ns: u32) void {
    impl.sleepNs(ns);
}

const LinuxImpl = struct {
    const linux = std.os.linux;

    fn open(path: [*:0]const u8) Error!fd_t {
        const rc = linux.open(path, .{ .ACCMODE = .RDWR }, 0);
        if (linux.errno(rc) != .SUCCESS) return error.SysFailed;
        return @intCast(rc);
    }

    fn close(fd: fd_t) void {
        _ = linux.close(fd);
    }

    fn ioctl(fd: fd_t, request: u32, arg: usize) Error!void {
        if (linux.errno(linux.ioctl(fd, request, arg)) != .SUCCESS) return error.SysFailed;
    }

    fn mmapShared(fd: fd_t, length: usize) Error![*]u8 {
        const rc = linux.mmap(null, length, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, fd, 0);
        if (linux.errno(rc) != .SUCCESS) return error.SysFailed;
        return @ptrFromInt(rc);
    }

    fn munmap(address: [*]u8, length: usize) void {
        _ = linux.munmap(@ptrCast(address), length);
    }

    fn sleepNs(ns: u32) void {
        var ts = linux.timespec{ .sec = 0, .nsec = ns };
        _ = linux.nanosleep(&ts, &ts);
    }
};

const DarwinImpl = struct {
    const darwin = @import("darwin");

    fn open(path: [*:0]const u8) Error!fd_t {
        return darwin.sys.open(path, darwin.types.O.RDWR, 0) catch error.SysFailed;
    }

    fn close(fd: fd_t) void {
        darwin.sys.close(fd);
    }

    fn ioctl(fd: fd_t, request: u32, arg: usize) Error!void {
        _ = darwin.sys.ioctl(fd, request, arg) catch return error.SysFailed;
    }

    fn mmapShared(fd: fd_t, length: usize) Error![*]u8 {
        const prot = darwin.types.PROT.READ | darwin.types.PROT.WRITE;
        return darwin.sys.mmap(null, length, prot, darwin.types.MAP.SHARED, fd, 0) catch error.SysFailed;
    }

    fn munmap(address: [*]u8, length: usize) void {
        darwin.sys.munmap(address, length);
    }

    fn sleepNs(ns: u32) void {
        _ = darwin.sys.select(0, null, null, ns) catch {};
    }
};
