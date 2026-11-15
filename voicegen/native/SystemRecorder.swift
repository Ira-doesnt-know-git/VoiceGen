import AVFoundation
import CoreAudio
import Foundation

struct CaptureError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

func check(_ status: OSStatus, _ action: String) throws {
    guard status == noErr else {
        throw CaptureError(message: "\(action) failed (Core Audio \(status)).")
    }
}

func propertyAddress(_ selector: AudioObjectPropertySelector) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress(
        mSelector: selector,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
}

// Used only on the IO callback's serial queue until AudioDeviceStop returns.
final class CaptureWriter {
    private var file: AVAudioFile?
    private var failure: Error?
    private var heardAudio = false

    init(url: URL, format: AVAudioFormat) throws {
        file = try AVAudioFile(
            forWriting: url,
            settings: [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVSampleRateKey: format.sampleRate,
                AVNumberOfChannelsKey: format.channelCount,
                AVLinearPCMBitDepthKey: 16,
                AVLinearPCMIsFloatKey: false,
                AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsNonInterleaved: false
            ],
            commonFormat: format.commonFormat,
            interleaved: format.isInterleaved
        )
    }

    func append(_ input: UnsafePointer<AudioBufferList>, format: AVAudioFormat) {
        guard failure == nil, let file,
              input.pointee.mNumberBuffers == 1, input.pointee.mBuffers.mNumberChannels == 1,
              input.pointee.mBuffers.mData != nil,
              let buffer = AVAudioPCMBuffer(pcmFormat: format, bufferListNoCopy: input, deallocator: nil),
              buffer.frameLength > 0 else { return }
        if !heardAudio, let samples = buffer.floatChannelData?[0] {
            heardAudio = UnsafeBufferPointer(start: samples, count: Int(buffer.frameLength))
                .contains { abs($0) > 0.0001 }
        }
        do {
            try file.write(from: buffer)
        } catch {
            failure = error
        }
    }

    func finish() throws {
        defer { file = nil }
        if let failure { throw failure }
        guard let file, heardAudio else {
            throw CaptureError(message: "No sound was captured. Play the source and try again.")
        }
        guard Double(file.length) >= file.fileFormat.sampleRate else {
            throw CaptureError(message: "Record at least one second of system audio.")
        }
    }
}

func publish(_ status: String, in directory: URL, error: String? = nil) throws {
    var payload = ["status": status]
    if let error { payload["error"] = error }
    let data = try JSONSerialization.data(withJSONObject: payload)
    try data.write(to: directory.appendingPathComponent("status.json"), options: .atomic)
}

func record(in directory: URL) throws {
    let manager = FileManager.default
    let stopFile = directory.appendingPathComponent("stop").path
    guard manager.fileExists(atPath: directory.path) else { return }
    if manager.fileExists(atPath: stopFile) {
        try publish("failed", in: directory, error: "Recording was canceled before it started.")
        return
    }
    let partial = directory.appendingPathComponent("partial.wav")
    defer { try? manager.removeItem(at: partial) }

    let description = CATapDescription(monoGlobalTapButExcludeProcesses: [])
    description.uuid = UUID()
    description.name = "VoiceGen System Audio"
    description.isPrivate = true
    description.muteBehavior = .unmuted
    var tap = AudioObjectID(kAudioObjectUnknown)
    try check(AudioHardwareCreateProcessTap(description, &tap), "Creating the system audio tap")
    defer { AudioHardwareDestroyProcessTap(tap) }

    var address = propertyAddress(kAudioTapPropertyFormat)
    var tapFormat = AudioStreamBasicDescription()
    var size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
    try check(AudioObjectGetPropertyData(tap, &address, 0, nil, &size, &tapFormat), "Reading the tap format")
    guard let format = AVAudioFormat(streamDescription: &tapFormat),
          format.sampleRate > 0, format.channelCount == 1, format.commonFormat == .pcmFormatFloat32 else {
        throw CaptureError(message: "The sound output returned an unsupported capture format.")
    }

    let specification: [String: Any] = [
        kAudioAggregateDeviceNameKey: "VoiceGen Recording",
        kAudioAggregateDeviceUIDKey: "local.voicegen.capture.\(UUID().uuidString)",
        kAudioAggregateDeviceIsPrivateKey: true,
        kAudioAggregateDeviceSubDeviceListKey: [] as CFArray,
        kAudioAggregateDeviceTapListKey: [[
            kAudioSubTapUIDKey: description.uuid.uuidString,
            kAudioSubTapDriftCompensationKey: true
        ]],
        kAudioAggregateDeviceTapAutoStartKey: true
    ]
    var aggregate = AudioObjectID(kAudioObjectUnknown)
    try check(AudioHardwareCreateAggregateDevice(specification as CFDictionary, &aggregate), "Creating the private recording device")
    defer { AudioHardwareDestroyAggregateDevice(aggregate) }

    let writer = try CaptureWriter(url: partial, format: format)
    let queue = DispatchQueue(label: "local.voicegen.system-audio")
    var proc: AudioDeviceIOProcID?
    try check(
        AudioDeviceCreateIOProcIDWithBlock(&proc, aggregate, queue) { _, input, _, _, _ in
            writer.append(input, format: format)
        },
        "Registering the recording callback"
    )
    guard let proc else { throw CaptureError(message: "Core Audio did not return a recording callback.") }
    defer { AudioDeviceDestroyIOProcID(aggregate, proc) }

    if manager.fileExists(atPath: stopFile) { return }
    try check(AudioDeviceStart(aggregate, proc), "Starting system audio recording")
    do {
        defer { AudioDeviceStop(aggregate, proc) }
        guard manager.fileExists(atPath: directory.path) else { return }
        try publish("recording", in: directory)
        let deadline = ProcessInfo.processInfo.systemUptime + 59
        while ProcessInfo.processInfo.systemUptime < deadline,
              manager.fileExists(atPath: directory.path),
              !manager.fileExists(atPath: stopFile) {
            Thread.sleep(forTimeInterval: 0.1)
        }
    }

    guard manager.fileExists(atPath: directory.path) else { return }
    try queue.sync { try writer.finish() }
    try manager.moveItem(at: partial, to: directory.appendingPathComponent("reference.wav"))
    try publish("ready", in: directory)
}

guard CommandLine.arguments.count == 2 else { exit(2) }
let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
do {
    try record(in: directory)
} catch {
    try? publish(
        "failed", in: directory,
        error: "\(error.localizedDescription) Check System Settings → Privacy & Security → Screen & System Audio Recording."
    )
    exit(1)
}
